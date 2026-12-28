#!/usr/bin/env python
"""Find the largest --max_batch_seconds that fits on this GPU, using made-up audio (no dataset needed).

    python scripts/find_batch.py --units data/prepared/units.json --out batch.txt
"""

import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gemma_asr import hub  # noqa: E402
from gemma_asr.model import GemmaCTC, ModelConfig, load_gemma_parts  # noqa: E402
from gemma_asr.units import Units  # noqa: E402


def run(model, opt, params, seconds: float, clip: float, device, steps: int) -> float:
    """Train on `seconds` of audio in clips of `clip` seconds; returns seconds of audio per second."""
    n, units = min(512, max(1, int(seconds / clip))), model.cfg.vocab_size
    lens = torch.full((n,), int(clip * 16000), device=device)
    tlens = torch.full((n,), max(1, int(clip * 5)), device=device)  # ~5 word pieces per second is a lot of speech
    t0 = 0.0
    for i in range(steps + 1):
        if i == 1:  # the first step includes warm-up
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        wav = torch.randn(n, int(clip * 16000), device=device) * 0.05
        targets = torch.randint(2, units, (int(tlens.sum()),), device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits, out_lens = model(wav, lens, specaug=True)
        logp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
        loss = F.ctc_loss(logp, targets, out_lens, tlens, blank=0, reduction="sum", zero_infinity=True) / tlens.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return steps * n * clip / (time.time() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units", required=True, help="units.json, local or hf://datasets/<owner>/<repo>/units.json")
    ap.add_argument("--sizes", type=int, nargs="*", default=[400, 600, 800, 1000, 1200, 1600, 2000, 2400, 3200])
    ap.add_argument("--max_memory", type=float, default=0.9, help="share of the GPU memory that may be used")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--d_model", type=int, default=768)
    ap.add_argument("--n_layers", type=int, default=8)
    ap.add_argument("--n_heads", type=int, default=12)
    ap.add_argument("--unfreeze_top_k", type=int, default=2)
    ap.add_argument("--out", default=None, help="write the chosen size to this file")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    units = Units.load(hub.download(args.units) if hub.is_remote(args.units) else args.units)
    encoder, emb = load_gemma_parts(units.model_id, units.gemma_ids)
    cfg = ModelConfig(vocab_size=len(units), d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
                      unfreeze_top_k=args.unfreeze_top_k, encoder_id=units.model_id)
    model = GemmaCTC(cfg, encoder, emb).to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5)
    total = torch.cuda.get_device_properties(device).total_memory / 1e9 if device.type == "cuda" else float("inf")
    best = 0
    print(f"{'batch (s)':>10s} {'peak GB':>8s} {'x realtime':>11s}   (GPU has {total:.0f} GB)")
    for size in args.sizes:
        try:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            speed = run(model, opt, params, size, 30.0, device, args.steps)  # long clips use the most memory ...
            run(model, opt, params, size, 5.0, device, 1)  # ... but check short ones too
        except torch.OutOfMemoryError:
            print(f"{size:10d}   does not fit")
            break
        peak = torch.cuda.max_memory_reserved() / 1e9 if device.type == "cuda" else 0.0
        ok = peak <= args.max_memory * total
        print(f"{size:10d} {peak:8.1f} {speed:11.0f}" + ("" if ok else "   too close to the limit"), flush=True)
        if not ok:
            break
        best = size
    if not best:
        sys.exit("even the smallest batch does not fit")
    print(f"use --max_batch_seconds {best}")
    if args.out:
        with open(args.out, "w") as f:
            f.write(str(best))


if __name__ == "__main__":
    main()
