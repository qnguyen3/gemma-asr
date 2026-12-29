#!/usr/bin/env python
"""Train the multilingual Nordic + English CTC reader on top of EmbeddingGemma 2.

Single GPU:   python scripts/train.py --data_dir data/prepared --out_dir runs/nordic_en
Several GPUs: torchrun --nproc_per_node 4 scripts/train.py --data_dir data/prepared --out_dir runs/nordic_en
Streaming:    python scripts/train.py --data_dir hf://datasets/<owner>/<repo> --out_dir runs/nordic_en
COSMOS:       see scripts/cosmos/

One step sees `max_batch_seconds` x `accum_steps` x world size seconds of padded audio.

Runs continue from <out_dir>/last.pt automatically (model, optimizer, data position, wandb run). Create the file
<out_dir>/STOP to save and stop. Exit code 75 means "stopped at --deadline, submit again to continue".
"""

import argparse
import contextlib
import json
import math
import os
import sys
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import asdict

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gemma_asr import hub  # noqa: E402
from gemma_asr.data import EvalSet, TrainStream, list_shards  # noqa: E402
from gemma_asr.model import GemmaCTC, ModelConfig, greedy_decode, load_gemma_parts  # noqa: E402
from gemma_asr.scoring import ErrorCounts, score_batch  # noqa: E402
from gemma_asr.units import Units  # noqa: E402


EXIT_CONTINUE = 75  # stopped before max_steps because of --deadline


def source_lang(name: str) -> str:
    prefix = name.split("_", 1)[0]
    return prefix if prefix in {"sv", "en", "da", "no", "fi"} else "other"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data/prepared", help="local folder or hf://datasets/<owner>/<repo>[@rev]")
    ap.add_argument("--units", default=None, help="default: <data_dir>/units.json")
    ap.add_argument("--out_dir", default="runs/nordic_en")
    ap.add_argument("--train_sources", nargs="*", default=None, help="default: all sources in <data_dir>/train")
    ap.add_argument("--source_weights", default="{}", help="JSON or a .json file: passes per source, 0 = leave out")
    ap.add_argument("--eval_sources", nargs="*", default=None, help="default: all sources in the eval split")
    ap.add_argument("--read_ahead", type=int, default=3, help="row groups each worker downloads ahead")
    ap.add_argument("--buffer_utts", type=int, default=4000, help="shuffle buffer per worker")
    ap.add_argument("--cache_dir", default=None, help="keep streamed data on this (node-local) disk for later passes")
    ap.add_argument("--eval_split", default="valid")
    ap.add_argument("--max_eval_utts", type=int, default=1500, help="per eval source")
    # model (scaled defaults for 5-language Nordic + English ASR on H200)
    ap.add_argument("--encoder_id", default="google/embeddinggemma-2")
    ap.add_argument("--d_model", type=int, default=768)
    ap.add_argument("--n_layers", type=int, default=8)
    ap.add_argument("--n_heads", type=int, default=12)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--no_layer_mix", action="store_true", help="use only the last encoder layer")
    ap.add_argument("--unfreeze_top_k", type=int, default=2, help="fine-tune the top K encoder layers")
    ap.add_argument("--head_init", choices=["text", "random"], default="text")
    ap.add_argument("--freeze_head", action="store_true")
    ap.add_argument("--no_specaug", action="store_true")
    # optimization
    ap.add_argument("--max_steps", type=int, default=40000)
    ap.add_argument("--max_batch_seconds", type=float, default=2400.0)
    ap.add_argument("--accum_steps", type=int, default=1, help="batches per optimizer step (for smaller GPUs)")
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--encoder_lr", type=float, default=5e-5, help="lr for unfrozen encoder layers")
    ap.add_argument("--warmup_steps", type=int, default=2000)
    ap.add_argument("--min_lr_ratio", type=float, default=0.05)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--num_workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--save_every", type=int, default=2000)
    ap.add_argument("--save_minutes", type=float, default=30, help="also save last.pt this often")
    ap.add_argument("--resume", default="auto", help="checkpoint path, 'auto' (<out_dir>/last.pt if present) or 'none'")
    ap.add_argument("--deadline", type=float, default=0, help="unix time at which the job is killed (0 = none)")
    ap.add_argument("--deadline_margin", type=float, default=15, help="save and stop this many minutes before it")
    ap.add_argument("--push_repo", default=None,
                    help="Hugging Face model repo whose best.pt is overwritten by each new best (made private if new)")
    ap.add_argument("--wandb", default=None, help="wandb project name (optional)")
    ap.add_argument("--wandb_name", default=None, help="run name (default: name of out_dir)")
    return ap.parse_args()


def setup_dist():
    if not torch.cuda.is_available():  # only useful for testing the pipeline
        if "RANK" not in os.environ:
            return 0, 1, torch.device("cpu")
        dist.init_process_group("gloo")
        return dist.get_rank(), dist.get_world_size(), torch.device("cpu")
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if "RANK" in os.environ:
        dist.init_process_group("nccl", device_id=device)
        return dist.get_rank(), dist.get_world_size(), device
    return 0, 1, device


def lr_lambda(step, warmup, max_steps, min_ratio):
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))


def load_checkpoint(args, log) -> dict | None:
    if args.resume == "none":
        return None
    if args.resume != "auto":
        return torch.load(args.resume, map_location="cpu", weights_only=False)
    for name in ("last.pt", "prev.pt"):
        path = os.path.join(args.out_dir, name)
        if os.path.exists(path):
            try:
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                log(f"found {path}")
                return ckpt
            except Exception as e:
                log(f"[warning] cannot read {path} ({type(e).__name__}: {e})")
    if any(os.path.exists(os.path.join(args.out_dir, n)) for n in ("last.pt", "prev.pt")):
        raise SystemExit(f"no readable checkpoint in {args.out_dir}; use --resume none to start over")
    return None


def init_wandb(args, cfg):
    """One wandb run per out_dir, continued by every job. wandb trouble never stops the training."""
    try:
        import wandb

        id_file = os.path.join(args.out_dir, "wandb_id.txt")
        if os.path.exists(id_file):
            run_id = open(id_file).read().strip()
        else:
            run_id = uuid.uuid4().hex[:8]
            with open(id_file, "w") as f:
                f.write(run_id)
        kw = dict(project=args.wandb, id=run_id, resume="allow", dir=args.out_dir,
                  name=args.wandb_name or os.path.basename(os.path.normpath(args.out_dir)),
                  config={**vars(args), "model": asdict(cfg)})
        try:
            run = wandb.init(**kw)
        except Exception as e:
            print(f"[wandb] {type(e).__name__}: {e}\n[wandb] logging offline; upload later with `wandb sync`", flush=True)
            run = wandb.init(**kw, mode="offline")
        # Plot against our own step: after a restart the steps since the last checkpoint are logged again.
        run.define_metric("step")
        run.define_metric("*", step_metric="step")
        return run
    except Exception as e:
        print(f"[wandb] disabled: {type(e).__name__}: {e}", flush=True)
        return None


class HubPush:
    """Keeps <repo>/best.pt on Hugging Face equal to the best model so far, without the optimizer state.

    Uploads run in the background. Trouble with the Hub is printed and never stops the training.
    """

    def __init__(self, repo_id: str, out_dir: str, resumed: bool):
        from huggingface_hub import HfApi

        self.api, self.repo_id, self.thread = HfApi(), repo_id, None
        self.path = os.path.join(out_dir, "best_model.pt")
        self._try("open", lambda: self.api.create_repo(repo_id, private=True, exist_ok=True))
        if resumed and os.path.exists(self.path):  # the last upload of an earlier job may have failed
            self._start("best model so far (job restarted)")

    def _try(self, what: str, fn):
        try:
            fn()
        except Exception as e:
            print(f"[hf] could not {what} {self.repo_id}: {type(e).__name__}: {e}", flush=True)

    def _start(self, message: str):
        def upload():
            self.api.upload_file(path_or_fileobj=self.path, path_in_repo="best.pt", repo_id=self.repo_id,
                                 commit_message=message)
            print(f"[hf] {self.repo_id}/best.pt is up to date: {message}", flush=True)

        self.thread = threading.Thread(target=self._try, args=("push to", upload))
        self.thread.start()

    def update(self, ckpt: dict, message: str):
        self.wait()  # never rewrite the file while it is being uploaded

        def write():
            torch.save(ckpt, self.path + ".tmp")
            os.replace(self.path + ".tmp", self.path)
            self._start(message)

        self._try("prepare a push to", write)

    def wait(self):
        if self.thread:
            self.thread.join()


@torch.no_grad()
def evaluate(model, units, eval_sets, rank, world, device, max_batch_seconds):
    model.eval()
    results = {}
    by_lang = defaultdict(list)
    for name, es in eval_sets.items():
        counts, example = ErrorCounts(), None
        n_batches = es.num_batches(rank, world, max_batch_seconds)
        for batch in tqdm(
            es.batches(rank, world, max_batch_seconds), total=n_batches,
            desc=f"eval {name}", unit="batch", dynamic_ncols=True, leave=False, disable=(rank != 0),
        ):
            wav, lens = batch["wav"].to(device, non_blocking=True), batch["wav_lens"].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits, out_lens = model(wav, lens)
            hyps = [units.decode(u) for u in greedy_decode(logits, out_lens)]
            counts += score_batch(batch["texts"], hyps)
            example = (batch["texts"][-1], hyps[-1])
        counts = counts.all_reduce(device)
        results[name] = counts.summary()
        if counts.ref_words:
            by_lang[source_lang(name)].append(results[name]["wer"])
        if rank == 0 and counts.ref_words:
            tqdm.write(
                f"  [eval] {name:18s} WER {results[name]['wer']:6.2%}  CER {results[name]['cer']:6.2%}  "
                f"({es.hours:.1f}h)"
            )
            if example:
                tqdm.write(f"         ref: {example[0]}\n         hyp: {example[1]}")
    model.train()
    if results:
        lang_avgs = {lang: sum(ws) / len(ws) for lang, ws in sorted(by_lang.items())}
        for lang, wer in lang_avgs.items():
            results[f"lang_{lang}_wer"] = wer
        # Macro-average across languages so English/Swedish eval sets don't skew checkpoint selection
        results["avg_wer"] = sum(lang_avgs.values()) / max(len(lang_avgs), 1)
        if rank == 0 and lang_avgs:
            summary = "  ".join(f"{k}:{v:.2%}" for k, v in lang_avgs.items())
            tqdm.write(f"  [eval] macro avg WER {results['avg_wer']:6.2%}  ({summary})")
    return results


def main():
    args = parse_args()
    rank, world, device = setup_dist()
    torch.manual_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.out_dir, exist_ok=True)
    log = (lambda *a: tqdm.write(" ".join(str(x) for x in a))) if rank == 0 else (lambda *a: None)

    ckpt = load_checkpoint(args, log)
    if hub.is_remote(args.data_dir):
        # Everybody uses the same dataset version, also after a restart.
        same_repo = ckpt and hub.split_url(ckpt.get("data_dir") or "hf://datasets/-/-")[0] == hub.split_url(args.data_dir)[0]
        args.data_dir = ckpt["data_dir"] if same_repo and "@" not in args.data_dir else hub.resolve(args.data_dir)
        log(f"streaming from {args.data_dir}")
    units_path = args.units or os.path.join(args.data_dir, "units.json")
    if hub.is_remote(units_path):
        units_path = hub.download(units_path)
    units = Units.load(units_path)
    log(f"units: {len(units)}  world size: {world}")

    # ---- model (rank 0 downloads / loads first)
    if rank != 0 and dist.is_initialized():
        dist.barrier()
    encoder, unit_emb = load_gemma_parts(args.encoder_id, units.gemma_ids)
    if rank == 0 and dist.is_initialized():
        dist.barrier()
    cfg = ModelConfig(
        encoder_id=args.encoder_id, vocab_size=len(units), d_model=args.d_model, n_layers=args.n_layers,
        n_heads=args.n_heads, dropout=args.dropout, layer_mix=not args.no_layer_mix,
        unfreeze_top_k=args.unfreeze_top_k, head_init=args.head_init, freeze_head=args.freeze_head,
    )
    model = GemmaCTC(cfg, encoder, unit_emb).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"trainable params: {n_train / 1e6:.1f}M  (encoder frozen except top {cfg.unfreeze_top_k} layers)")

    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
    other = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    decay = [p for p in other if p.ndim >= 2]
    no_decay = [p for p in other if p.ndim < 2]
    groups = [
        {"params": decay, "weight_decay": args.weight_decay, "lr": args.lr},
        {"params": no_decay, "weight_decay": 0.0, "lr": args.lr},
    ]
    if enc_params:
        groups.append({"params": enc_params, "weight_decay": args.weight_decay, "lr": args.encoder_lr})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8, fused=device.type == "cuda")
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, args.warmup_steps, args.max_steps, args.min_lr_ratio)
    )

    step = 0
    best = float("inf")
    data_state = {}
    if ckpt:
        if ckpt["config"] != model.config_dict() or ckpt["unit_gemma_ids"] != units.gemma_ids:
            raise SystemExit("the checkpoint was made with another model or vocabulary; use a new --out_dir")
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        missing = [k for k in missing if not k.startswith("encoder.")]
        if missing or unexpected:
            raise SystemExit(f"bad checkpoint: missing={missing} unexpected={unexpected}")
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        step, best, data_state = ckpt["step"], ckpt.get("best", best), ckpt.get("data_state", {})
        log(f"resumed at step {step}")
        del ckpt

    ddp = DDP(model, device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False) if dist.is_initialized() else model

    # ---- data
    text = args.source_weights
    weights = json.load(open(text)) if text.endswith(".json") else json.loads(text)
    shards = list_shards(args.data_dir, "train", args.train_sources)
    if unknown := sorted(set(weights) - set(shards)):
        log(f"[warning] weights for sources that are not used: {', '.join(unknown)}")
    train_files = [f for fs in shards.values() for f in fs]
    assert train_files, "no training shards found"
    stream = TrainStream(
        train_files, units_path, rank=rank, world_size=world, seed=args.seed,
        max_batch_seconds=args.max_batch_seconds, buffer_utts=args.buffer_utts, source_weights=weights,
        read_ahead=args.read_ahead, cache_dir=args.cache_dir, start=data_state,
    )
    loader = DataLoader(stream, batch_size=None, num_workers=args.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if args.num_workers else None, persistent_workers=args.num_workers > 0,
                        multiprocessing_context="forkserver" if args.num_workers else None)
    n_workers = max(1, args.num_workers)
    positions = [stream._start_position(rank * n_workers + w, world * n_workers) for w in range(n_workers)]
    items_per_worker = max(1, len(stream.epoch_items(0)) // (world * n_workers))
    if rank != 0 and dist.is_initialized():
        dist.barrier()  # rank 0 downloads the eval files first
    eval_sets = {
        name: EvalSet(files, args.max_eval_utts, seed=args.seed)
        for name, files in list_shards(args.data_dir, args.eval_split, args.eval_sources).items()
    }
    if rank == 0 and dist.is_initialized():
        dist.barrier()
    log(f"train shards: {len(stream.files)}  eval sets: {', '.join(f'{k} ({v.hours:.1f}h)' for k, v in eval_sets.items())}")

    wb = init_wandb(args, cfg) if args.wandb and rank == 0 else None
    push = HubPush(args.push_repo, args.out_dir, resumed=step > 0) if args.push_repo and rank == 0 else None

    def save(name, extra=None):
        """Called by all ranks at the same step; rank 0 writes."""
        all_pos = [positions]
        if dist.is_initialized():
            all_pos = [None] * world
            dist.all_gather_object(all_pos, positions)
        if rank != 0:
            return
        ckpt = {
            "model": model.trainable_state_dict(), "config": model.config_dict(), "units": units_path,
            "unit_gemma_ids": units.gemma_ids, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
            "step": step, "best": best, "args": vars(args), "data_dir": args.data_dir,
            "data_state": {"positions": [p for ps in all_pos for p in ps]}, **(extra or {}),
        }
        tmp = os.path.join(args.out_dir, name + ".tmp")
        with open(tmp, "wb") as f:
            torch.save(ckpt, f)
            f.flush()
            os.fsync(f.fileno())
        path = os.path.join(args.out_dir, name)
        if name == "last.pt" and os.path.exists(path):
            os.replace(path, os.path.join(args.out_dir, "prev.pt"))
        os.replace(tmp, path)

    def requested(save_due: bool) -> tuple[bool, bool]:
        """(save now, stop now), decided by rank 0 so that all ranks agree."""
        stop = os.path.exists(stop_file) or (args.deadline and time.time() > args.deadline - 60 * args.deadline_margin)
        flags = torch.tensor([float(save_due), float(bool(stop))], device=device)
        if dist.is_initialized():
            dist.broadcast(flags, 0)
        return bool(flags[0]), bool(flags[1])

    # ---- train
    stop_file, stopped, t_save, t_wait = os.path.join(args.out_dir, "STOP"), False, time.time(), 0.0
    if rank == 0 and os.path.exists(stop_file):
        os.remove(stop_file)  # left over from the previous job
    trainable = [p for g in groups for p in g["params"]]
    model.train()
    metrics_f = open(os.path.join(args.out_dir, "metrics.jsonl"), "a") if rank == 0 else None
    t_last, audio_acc, loss_acc, n_acc, skipped = time.time(), 0.0, 0.0, 0, 0
    data_iter = iter(loader)
    pbar = tqdm(
        total=args.max_steps, initial=step, desc="train", unit="step",
        dynamic_ncols=True, disable=(rank != 0),
    )
    while step < args.max_steps:
        opt.zero_grad(set_to_none=True)
        for micro in range(args.accum_steps):
            t0 = time.time()
            batch = next(data_iter)
            t_wait += time.time() - t0
            w, epoch, item = batch["pos"]
            positions[w] = (epoch, item)
            wav, lens = batch["wav"].to(device, non_blocking=True), batch["wav_lens"].to(device, non_blocking=True)
            targets, tlens = batch["targets"].to(device, non_blocking=True), batch["target_lens"].to(device)
            sync = micro + 1 == args.accum_steps or not dist.is_initialized()
            with contextlib.nullcontext() if sync else ddp.no_sync():
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    logits, out_lens = ddp(wav, lens, specaug=not args.no_specaug)
                log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)  # (T, B, V)
                loss_sum = F.ctc_loss(
                    log_probs, targets, out_lens, tlens, blank=0, reduction="sum", zero_infinity=True
                )
                loss = loss_sum / tlens.sum().clamp(min=1) / args.accum_steps
                loss.backward()
            audio_acc += float(lens.sum()) / 16000
            loss_acc += loss.item()
            del logits, log_probs, loss_sum, loss
        gnorm = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
        if torch.isfinite(gnorm):
            opt.step()
        else:
            skipped += 1
        sched.step()
        step += 1
        pbar.update(1)

        n_acc += 1
        if step % args.log_every == 0:
            dt = time.time() - t_last
            stats = torch.tensor([audio_acc, loss_acc / n_acc], device=device)
            if dist.is_initialized():
                dist.all_reduce(stats)
            audio_all, loss_avg = stats[0].item(), stats[1].item() / world
            rec = {
                "step": step, "loss": loss_avg, "lr": sched.get_last_lr()[0], "grad_norm": float(gnorm),
                "audio_hours_per_s": audio_all / 3600 / dt, "rtf_x": audio_all / dt, "s_per_step": dt / n_acc,
                "skipped": skipped, "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0,
                "data_wait": t_wait / dt,  # share of the time the GPU waited for data
                "epoch": sum(e + min(1.0, k / items_per_worker) for e, k in positions) / len(positions),
            }
            pbar.set_postfix(loss=f"{loss_avg:.3f}", xRT=f"{rec['rtf_x']:.0f}", mem=f"{rec['gpu_mem_gb']:.0f}G")
            if model.layer_logits is not None and step % (args.log_every * 10) == 0:
                rec["layer_weights"] = [round(x, 3) for x in torch.softmax(model.layer_logits.float(), 0).tolist()]
            log(
                f"step {step:6d}  loss {loss_avg:.3f}  lr {rec['lr']:.2e}  gnorm {rec['grad_norm']:.2f}  "
                f"{rec['s_per_step']:.2f}s/step  {rec['rtf_x']:.0f}x realtime  "
                f"mem {rec['gpu_mem_gb']:.1f}GB  data wait {rec['data_wait']:.0%}  epoch {rec['epoch']:.3f}" + (f"\n  layer weights {rec['layer_weights']}" if "layer_weights" in rec else "")
            )
            if metrics_f:
                metrics_f.write(json.dumps(rec) + "\n")
                metrics_f.flush()
            if wb:
                wb.log({k: v for k, v in rec.items() if k != "layer_weights"})
            t_last, audio_acc, loss_acc, n_acc, t_wait = time.time(), 0.0, 0.0, 0, 0.0

        if step % args.eval_every == 0 or step == args.max_steps:
            log(f"[eval @ step {step}]")
            res = evaluate(model, units, eval_sets, rank, world, device, args.max_batch_seconds)
            if rank == 0 and res:
                metrics_f.write(json.dumps({"step": step, "eval": res}) + "\n")
                metrics_f.flush()
                if wb:
                    wb_metrics = {"step": step}
                    for k, v in res.items():
                        if isinstance(v, dict):
                            wb_metrics[f"eval/{k}/wer"] = v["wer"]
                            wb_metrics[f"eval/{k}/cer"] = v["cer"]
                        else:
                            wb_metrics[f"eval/{k}"] = v
                    wb.log(wb_metrics)
            is_best = torch.tensor([float(rank == 0 and bool(res) and res["avg_wer"] < best)], device=device)
            if dist.is_initialized():
                dist.broadcast(is_best, 0)
            if is_best.item():
                best = res["avg_wer"]
                save("best.pt", {"eval": res})
                log(f"  new best macro avg WER {best:.2%} -> best.pt")
                if push:
                    push.update({"model": model.trainable_state_dict(), "config": model.config_dict(),
                                 "unit_gemma_ids": units.gemma_ids, "step": step, "best": best, "eval": res},
                                f"step {step}: macro avg WER {best:.2%}")
            t_last, audio_acc, loss_acc, n_acc, t_wait = time.time(), 0.0, 0.0, 0, 0.0

        save_now = step % args.save_every == 0 or step == args.max_steps
        if step % 5 == 0 or save_now:
            due, stopped = requested(time.time() - t_save > 60 * args.save_minutes)
            if save_now or due or stopped:
                save("last.pt")
                t_save = time.time()
                log(f"saved last.pt at step {step}")
            if stopped:
                break

    pbar.close()
    finished = step >= args.max_steps
    by_user = stopped and os.path.exists(stop_file)
    log("done." if finished else f"stopped at step {step}/{args.max_steps}; submit the same job again to continue.")
    if wb:
        wb.finish()
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    if push:
        push.wait()
    if not finished and not by_user:
        sys.stdout.flush()
        sys.exit(EXIT_CONTINUE)


if __name__ == "__main__":
    main()
