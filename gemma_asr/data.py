"""Data loading for prepared shards.

Prepared shards (written by scripts/prepare_data.py) are parquet files with columns
    audio: 16 kHz mono bytes (train: Ogg/Opus or FLAC, valid/test: FLAC)    text: normalized transcript
    duration: seconds (float32)                source: dataset name

Training uses an infinite, sharded, shuffled stream of *row groups* with duration-bucketed dynamic batches
(`max_batch_seconds` of padded audio per GPU). Training is step-based, so DDP ranks never disagree about
epoch boundaries.

`data_dir` is a local folder or a Hugging Face dataset (`hf://datasets/<owner>/<repo>[@revision]`); training data is
then streamed (see hub.py) and only the small eval files are downloaded.
"""

import glob
import io
import os
import random
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from torch.utils.data import IterableDataset, get_worker_info

from . import hub
from .units import Units

FRAME_RATE = 25  # encoder output frames per second (40 ms)


def list_shards(data_dir: str, split: str, sources: list[str] | None = None) -> dict[str, list[str]]:
    """Returns {source: [parquet files]} for data_dir/<split>/<source>/*.parquet."""
    out = {}
    if hub.is_remote(data_dir):
        for f in hub.list_files(data_dir, f"{split}/"):
            name = f.split("/")[-2]
            if f.endswith(".parquet") and (not sources or name in sources):
                out.setdefault(name, []).append(f)
        return out
    for src_dir in sorted(glob.glob(os.path.join(data_dir, split, "*"))):
        name = os.path.basename(src_dir)
        if sources and name not in sources:
            continue
        files = sorted(glob.glob(os.path.join(src_dir, "*.parquet")))
        if files:
            out[name] = files
    return out


def decode_audio(b: bytes) -> np.ndarray:
    x, _ = sf.read(io.BytesIO(b), dtype="int16")
    return x


def collate(wavs: list[np.ndarray], targets: list[list[int]] | None, texts: list[str]) -> dict:
    lens = torch.tensor([len(w) for w in wavs], dtype=torch.long)
    wav = torch.zeros(len(wavs), int(lens.max()), dtype=torch.float32)
    for i, w in enumerate(wavs):
        wav[i, : len(w)] = torch.from_numpy(w.astype(np.float32) / 32768.0)
    batch = {"wav": wav, "wav_lens": lens, "texts": texts}
    if targets is not None:
        batch["targets"] = torch.tensor([t for ts in targets for t in ts], dtype=torch.long)
        batch["target_lens"] = torch.tensor([len(ts) for ts in targets], dtype=torch.long)
    return batch


class TrainStream(IterableDataset):
    """Infinite stream of training batches.

    Each pass over the data visits every row group `weight` times on average; the fractional part is redrawn on every
    pass, so a source with weight 0.3 contributes a different 30% each time. Weight 0 leaves a source out.

    Every batch carries `pos` = (worker, epoch, next item). Feeding the last seen positions back as `start` resumes
    where the stream stopped (rows that were still in a shuffle buffer are at most repeated or skipped once).
    """

    def __init__(
        self,
        files: list[str],
        units_path: str,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 0,
        max_batch_seconds: float = 1200.0,
        max_batch_size: int = 512,
        buffer_utts: int = 4000,
        source_weights: dict[str, float] | None = None,
        read_ahead: int = 3,
        cache_dir: str | None = None,
        start: dict | None = None,
    ):
        weights = source_weights or {}
        self.units_path = units_path
        self.rank, self.world_size, self.seed = rank, world_size, seed
        self.max_batch_seconds = max_batch_seconds
        self.max_batch_size = max_batch_size
        self.buffer_utts = buffer_utts
        self.read_ahead, self.cache_dir, self.start = read_ahead, cache_dir, start or {}
        weight = {f: float(weights.get(os.path.basename(os.path.dirname(f)), 1.0)) for f in files}
        self.files = [f for f in files if weight[f] > 0]
        self.meta = hub.read_metadata(self.files)
        # (file, row_group, weight)
        self.row_groups = [(f, rg, weight[f]) for f in self.files for rg in range(self.meta[f].num_row_groups)]

    def epoch_items(self, epoch: int) -> list[tuple[str, int]]:
        """Shuffled work items of one pass; identical on every worker of every rank."""
        rng = random.Random(f"{self.seed}:{epoch}")
        items = []
        for f, rg, w in self.row_groups:
            items += [(f, rg)] * (int(w) + (rng.random() < w - int(w)))
        rng.shuffle(items)
        return items

    def _start_position(self, gid: int, total: int) -> tuple[int, int]:
        pos = self.start.get("positions") or []
        if not pos:
            return 0, 0
        if len(pos) == total:
            return tuple(pos[gid])
        # Different number of GPUs or workers: continue from the average progress of the old ones.
        n = len(self.row_groups) and len(self.epoch_items(0))
        done = sum(e * n + k * len(pos) for e, k in pos) / len(pos)
        return int(done // n), int(done % n) // total

    def _read(self, items: list[tuple[str, int]], pool: ThreadPoolExecutor):
        """Yield the rows of each item in order while the next `read_ahead` items download in the background."""
        queue, it = deque(), iter(items)
        while True:
            while len(queue) <= self.read_ahead and (nxt := next(it, None)) is not None:
                queue.append(pool.submit(hub.read_row_group, nxt[0], self.meta[nxt[0]], nxt[1], self.cache_dir))
            if not queue:
                return
            yield queue.popleft().result()

    def _batches_from_buffer(self, buf: list, rng: random.Random):
        buf.sort(key=lambda r: r[2])
        batches, cur, cur_max = [], [], 0.0
        for r in buf:
            m = max(cur_max, r[2])
            if cur and (m * (len(cur) + 1) > self.max_batch_seconds or len(cur) >= self.max_batch_size):
                batches.append(cur)
                cur, m = [], r[2]
            cur.append(r)
            cur_max = m
        if cur:
            batches.append(cur)
        rng.shuffle(batches)
        return batches

    def _make_batch(self, rows: list, units: Units) -> dict | None:
        texts = [r[1] for r in rows]
        targets = units.encode(texts)
        wavs, keep_t, keep_txt = [], [], []
        for (audio, text, dur), tgt in zip(rows, targets):
            # CTC needs at least one frame per label (+ separating blanks for repeats)
            if not tgt or len(tgt) > dur * FRAME_RATE - 2:
                continue
            try:
                wav = decode_audio(audio)
            except sf.LibsndfileError as e:  # one unreadable clip must not kill a multi-day run
                print(f"[data] skipping undecodable clip ({dur:.2f}s): {e}", flush=True)
                continue
            wavs.append(wav)
            keep_t.append(tgt)
            keep_txt.append(text)
        if not wavs:
            return None
        return collate(wavs, keep_t, keep_txt)

    def __iter__(self):
        units = Units.load(self.units_path)
        wi = get_worker_info()
        n_workers, wid = (wi.num_workers, wi.id) if wi else (1, 0)
        gid, total = self.rank * n_workers + wid, self.world_size * n_workers
        epoch, first = self._start_position(gid, total)
        with ThreadPoolExecutor(self.read_ahead + 1) as pool:
            while True:
                rng = random.Random(f"{self.seed}:{epoch}:{gid}:{first}")
                mine = self.epoch_items(epoch)[gid::total]
                buf, pos = [], (wid, epoch, first)
                for k, rows in enumerate(self._read(mine[first:], pool), start=first + 1):
                    buf.extend(rows)
                    if len(buf) < self.buffer_utts and k < len(mine):
                        continue
                    rng.shuffle(buf)
                    n = len(buf) if k == len(mine) else self.buffer_utts
                    head, buf = buf[:n], buf[n:]
                    batches = self._batches_from_buffer(head, rng)
                    for i, b in enumerate(batches):
                        batch = self._make_batch(b, units)
                        if batch is not None:
                            done = i + 1 == len(batches)
                            batch["pos"] = ((wid, epoch, k) if done else pos)
                            yield batch
                    pos = (wid, epoch, k)
                epoch, first = epoch + 1, 0


class EvalSet:
    """A fixed, length-sorted list of utterances, sharded across ranks."""

    def __init__(self, files: list[str], max_utts: int | None = None, seed: int = 0):
        rows = []
        for f in files:
            t = pq.read_table(hub.download(f) if hub.is_remote(f) else f, columns=["audio", "text", "duration"])
            rows += list(zip(t.column("audio").to_pylist(), t.column("text").to_pylist(),
                             t.column("duration").to_pylist()))
        if max_utts and len(rows) > max_utts:
            random.Random(seed).shuffle(rows)
            rows = rows[:max_utts]
        self.rows = sorted(rows, key=lambda r: r[2])
        self.hours = sum(r[2] for r in self.rows) / 3600

    def num_batches(self, rank: int = 0, world_size: int = 1, max_batch_seconds: float = 1200.0) -> int:
        mine = self.rows[rank::world_size]
        n, cur_len = 0, 0
        for r in mine:
            if cur_len and r[2] * (cur_len + 1) > max_batch_seconds:
                n += 1
                cur_len = 0
            cur_len += 1
        return n + (1 if cur_len else 0)

    def batches(self, rank: int = 0, world_size: int = 1, max_batch_seconds: float = 1200.0):
        mine = self.rows[rank::world_size]
        cur = []
        for r in mine:
            if cur and r[2] * (len(cur) + 1) > max_batch_seconds:
                yield collate([decode_audio(x[0]) for x in cur], None, [x[1] for x in cur])
                cur = []
            cur.append(r)
        if cur:
            yield collate([decode_audio(x[0]) for x in cur], None, [x[1] for x in cur])
