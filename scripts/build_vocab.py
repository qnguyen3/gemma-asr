#!/usr/bin/env python
"""Build the CTC unit inventory (a subset of Gemma tokens) from prepared training transcripts.

Reads from `<data_dir>/transcripts/train/*.txt.gz` if present (written by prepare_data.py even when
audio Parquet shards are uploaded and deleted locally), otherwise falls back to `<data_dir>/train/*/*.parquet`.

    python scripts/build_vocab.py --data_dir data/prepared --out data/prepared/units.json --max_vocab 32000
"""

import argparse
import glob
import gzip
import os
import sys

import pyarrow.parquet as pq
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gemma_asr.data import list_shards  # noqa: E402
from gemma_asr.units import Units  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data/prepared")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model_id", default="google/embeddinggemma-2")
    ap.add_argument("--min_count", type=int, default=5, help="rarer Gemma tokens map to <unk>")
    ap.add_argument("--max_vocab", type=int, default=32000, help="max CTC units incl. blank+unk (0 = uncapped)")
    args = ap.parse_args()
    out = args.out or os.path.join(args.data_dir, "units.json")

    txt_files = sorted(glob.glob(os.path.join(args.data_dir, "transcripts", "train", "*.txt.gz")))
    shards = list_shards(args.data_dir, "train")
    assert txt_files or shards, f"no transcripts or training shards found under {args.data_dir}"

    def texts():
        if txt_files:
            for f in tqdm(txt_files, desc="Reading transcripts", unit="file", dynamic_ncols=True):
                with gzip.open(f, "rt", encoding="utf-8") as fh:
                    for line in fh:
                        s = line.strip()
                        if s:
                            yield s
        else:
            all_files = [f for files in shards.values() for f in files]
            for f in tqdm(all_files, desc="Reading shards", unit="shard", dynamic_ncols=True):
                yield from pq.read_table(f, columns=["text"]).column("text").to_pylist()

    src_desc = f"{len(txt_files)} transcript logs" if txt_files else f"{sum(len(v) for v in shards.values())} parquet shards"
    print(f"building vocab from {src_desc} (min_count={args.min_count}, max_vocab={args.max_vocab})...", flush=True)
    units, stats = Units.build(args.model_id, texts(), min_count=args.min_count, max_vocab=args.max_vocab)
    units.save(out, extra={"stats": stats})
    print(f"wrote {out}: {len(units)} units (incl. blank+unk)")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print("  most frequent:", units.tokenizer.convert_ids_to_tokens(units.gemma_ids[:30]))


if __name__ == "__main__":
    main()
