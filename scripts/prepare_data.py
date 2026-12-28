#!/usr/bin/env python
"""Download and convert Tier 2 Nordic + English ASR datasets (sv, en, da, no, fi) to uniform Parquet shards.

Train audio is stored as Opus (`--opus_kbps`, default 48; 0 = FLAC). Valid/test audio is always lossless FLAC.

Designed for high-throughput, disk-bounded preparation on a Hetzner CCX63 (48 vCPUs, 192 GB RAM, 960 GB NVMe, 10 Gbps):
  * Processes Hugging Face datasets in bounded shard batches (`--batch_files`, default 48) so peak disk stays <300 GB.
  * Supports HF Parquet, HF Arrow (`datasets.save_to_disk` repos), HF tar+JSONL archives (NbAiLab NST/NPSC, NB Samtale),
    and external archives (Stortinget SSC, Aalto Finnish Parliament Zenodo/Kielipankki, Lahjoita puhetta).
  * Resumable across interruptions and even after `--delete_prepared` via `done_shards.json` + `.stats.json`.
  * Saves lightweight gzipped train transcripts (`<out_dir>/transcripts/train/<source>.txt.gz`) so `build_vocab.py`
    can build `units.json` even after audio Parquet shards are uploaded and deleted locally.
  * Can upload each completed batch to Hugging Face (`--upload_repo`, using hf_xet) and/or rsync directly to
    Berzelius (`--rsync_dest`) before freeing local disk (`--delete_prepared`).

Examples:
  # Tiny smoke test (all 5 languages via FLEURS, ~60h total, no gated repos):
  python scripts/prepare_data.py --sources sv_fleurs en_fleurs da_fleurs no_fleurs fi_fleurs --out_dir data/smoke

  # Full Tier 2 (~35k h) on CCX63, streaming straight to a private HF repo (or rsync to Berzelius):
  python scripts/prepare_data.py --out_dir data/prepared --raw_dir data/raw --workers 48 \
      --batch_files 48 --delete_raw --upload_repo <your-org>/<your-private-repo> --delete_prepared
"""

import argparse
import fnmatch
import glob
import gzip
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from multiprocessing import Pool

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import soxr
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gemma_asr.text import normalize_text  # noqa: E402

SR = 16000
ROW_GROUP = 512
SHARD_TARGET_ROWS = 24576  # ~40-50 h (~2.5-3.5 GB) per shard for external stream sources (low file count for HPC)
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".mp4", ".webm", ".sph")

# ---------------------------------------------------------------------------
# Tier 2 Source Registry (~35,000 h target: ~14k sv, ~12k en, ~3k da, ~3k no, ~3k fi)
#
# Fields:
#   lang:         sv | en | da | no | fi
#   kind:         hf_parquet (.parquet or .arrow files) | hf_tar | external_ssc | external_fi_parl_eval | external_local
#   repo:         Hugging Face dataset repo ID (for hf_* kinds)
#   revision:     optional git revision (e.g. "refs/convert/parquet")
#   audio:        audio column name in Parquet (default "audio")
#   text:         text column name or tuple of candidate names
#   splits:       {train|valid|test: [glob patterns]}
#   max_shards:   optional Tier 2 train shard cap (overridden by --no_caps)
#   max_hours:    optional Tier 2 train hour cap for external streams (overridden by --no_caps)
#   restricted:   True for research-only / gated corpora (blocked from public HF upload unless --allow_restricted_upload)
#   default:      included in default Tier 2 run (True unless omitted/opt-in)
# ---------------------------------------------------------------------------
SOURCES = {
    # ========================== SWEDISH (~14,000 h) ==========================
    # ~23,500 h total across 944 parquet shards (~25 h/shard). Tier 2 cap: 540 shards (~13,000 h).
    "sv_rixvox2": dict(
        lang="sv", kind="hf_parquet", repo="KBLab/rixvox-v2",
        text=("text", "text_normalized"), audio="audio",
        splits={"train": ["data/rixvox_*.parquet"]},
        max_shards=540, rixvox_filter=True, restricted=False,
    ),
    # ~378 h studio read Swedish across dialects (Arrow files; the auto-converted parquet branch is only partial).
    "sv_nst": dict(
        lang="sv", kind="hf_parquet", repo="KTH/nst",
        text=("text", "text_normalised"), audio="audio",
        splits={"train": ["train/data-*.arrow"]},
        restricted=False,
    ),
    # Cleaned YouTube Swedish (Whisper-large-v3 + Qwen2.5 punctuation/filtering). `ast` rows also carry an English
    # translation, but their `text` is the source-language transcript, and they are most of the hours.
    "sv_yodas_granary": dict(
        lang="sv", kind="hf_parquet", repo="espnet/yodas-granary",
        text="text", audio="audio",
        splits={"train": ["data/sv000/asr_only/*.parquet", "data/sv000/ast/*.parquet"]},
        restricted=False,
    ),
    # Common Voice 17 Swedish (~45 h validated).
    "sv_cv17": dict(
        lang="sv", kind="hf_parquet", repo="fixie-ai/common_voice_17_0",
        text="sentence", audio="audio",
        splits={
            "train": ["sv-SE/train/*/*.parquet"],
            "valid": ["sv-SE/validation/*/*.parquet"],
            "test": ["sv-SE/test/*/*.parquet"],
        },
        restricted=False,
    ),
    # FLEURS Swedish (~12 h, standard benchmark).
    "sv_fleurs": dict(
        lang="sv", kind="hf_parquet", repo="google/fleurs",
        text="raw_transcription", audio="audio",
        splits={
            "train": ["parquet-data/sv_se/train-*"],
            "valid": ["parquet-data/sv_se/validation-*"],
            "test": ["parquet-data/sv_se/test-*"],
        },
        restricted=False,
    ),
    # Klang Swedish Dialects benchmark (eval only).
    "sv_klang": dict(
        lang="sv", kind="hf_parquet", repo="KlangAI/klang-dialects",
        text="text", audio="audio",
        splits={"test": ["data/sv/clean/test-*.parquet"]},
        restricted=False,
    ),
    # Optional manually-gated clean YouTube Swedish (~112 h); enable with --sources ... sv_yodalingua.
    "sv_yodalingua": dict(
        lang="sv", kind="hf_parquet", repo="Thomcles/YodaLingua-Swedish",
        text=("text", "transcription", "sentence"), audio="audio",
        splits={"train": ["data/train-*.parquet"]},
        restricted=True, default=False,
    ),

    # ========================== ENGLISH (~12,000 h) ==========================
    # LoquaciousSet: 25,000 h across 6,323 large shards (~4 h/shard). Tier 2 cap: 1,500 shards (~6,000 h).
    # Note: audio column is "wav" (not "audio").
    "en_loquacious": dict(
        lang="en", kind="hf_parquet", repo="speechbrain/LoquaciousSet",
        text="text", audio="wav",
        splits={
            "train": ["large/train-*.parquet"],
            "valid": ["dev/dev-*.parquet"],
            "test": ["test/test-*.parquet"],
        },
        max_shards=1500, restricted=False,
    ),
    # GigaSpeech L (~2,500 h podcasts/YouTube/audiobooks). Gated (auto 1-click on HF), research terms.
    "en_gigaspeech": dict(
        lang="en", kind="hf_parquet", repo="speechcolab/gigaspeech",
        text=("text", "transcription"), audio="audio",
        splits={
            "train": ["parquet-data/l/train-*.parquet"],
            "valid": ["parquet-data/dev/validation-*.parquet"],
            "test": ["parquet-data/test/test-*.parquet"],
        },
        restricted=True,
    ),
    # SPGISpeech L (5,000 h across 140 shards, corporate earnings calls). Gated (auto 1-click), non-commercial.
    # Tier 2 cap: 56 shards (~2,000 h).
    "en_spgispeech": dict(
        lang="en", kind="hf_parquet", repo="kensho/spgispeech",
        text=("transcript", "transcription", "text"), audio="audio",
        splits={
            "train": ["L/train-*.parquet"],
            "valid": ["dev/validation-*.parquet"],
            "test": ["test/test-*.parquet"],
        },
        max_shards=56, restricted=True,
    ),
    # LibriSpeech (~960 h, standard benchmark).
    "en_librispeech": dict(
        lang="en", kind="hf_parquet", repo="openslr/librispeech_asr",
        text="text", audio="audio",
        splits={
            "train": ["all/train.clean.100/*.parquet", "all/train.clean.360/*.parquet", "all/train.other.500/*.parquet"],
            "valid": ["all/validation.clean/*.parquet", "all/validation.other/*.parquet"],
            "test": ["all/test.clean/*.parquet", "all/test.other/*.parquet"],
        },
        restricted=False,
    ),
    # VoxPopuli English (~543 h EU Parliament — heavy L2/European accents).
    "en_voxpopuli": dict(
        lang="en", kind="hf_parquet", repo="facebook/voxpopuli",
        text=("normalized_text", "raw_text"), audio="audio",
        splits={
            "train": ["en/train-*.parquet"],
            "valid": ["en/validation-*.parquet"],
            "test": ["en/test-*.parquet"],
        },
        restricted=False,
    ),
    # AMI Meeting Corpus (~100 h close + far-field meetings).
    "en_ami": dict(
        lang="en", kind="hf_parquet", repo="edinburghcstr/ami",
        text="text", audio="audio",
        splits={
            "train": ["ihm/train-*.parquet", "sdm/train-*.parquet"],
            "valid": ["ihm/validation-*.parquet", "sdm/validation-*.parquet"],
            "test": ["ihm/test-*.parquet", "sdm/test-*.parquet"],
        },
        restricted=False,
    ),
    # Common Voice 17 English (flat layout en/train-*.parquet). Tier 2 cap: 40 shards (~400 h).
    "en_cv17": dict(
        lang="en", kind="hf_parquet", repo="fixie-ai/common_voice_17_0",
        text="sentence", audio="audio",
        splits={
            "train": ["en/train-*.parquet"],
            "valid": ["en/validation-*.parquet"],
            "test": ["en/test-*.parquet"],
        },
        max_shards=40, restricted=False,
    ),
    # Earnings22 (~119 h accented financial calls, eval benchmark only).
    "en_earnings22": dict(
        lang="en", kind="hf_parquet", repo="distil-whisper/earnings22",
        text="transcription", audio="audio",
        splits={"test": ["chunked/test-*.parquet"]},
        restricted=False,
    ),
    # FLEURS English (~12 h).
    "en_fleurs": dict(
        lang="en", kind="hf_parquet", repo="google/fleurs",
        text="raw_transcription", audio="audio",
        splits={
            "train": ["parquet-data/en_us/train-*"],
            "valid": ["parquet-data/en_us/validation-*"],
            "test": ["parquet-data/en_us/test-*"],
        },
        restricted=False,
    ),

    # ========================== DANISH (~3,000 h) ============================
    # Unified Danish ASR (bundles FT Speech, NST Danish, Common Voice, VoxPopuli, CoRal; 684 shards).
    "da_unified": dict(
        lang="da", kind="hf_parquet", repo="syvai/danish-asr-unified",
        text="text", audio="audio",
        splits={"train": ["data/train-*.parquet"]},
        restricted=True,
    ),
    # CoRal v3 (read-aloud + conversational across Danish dialects). Gated (auto 1-click, OpenRAIL-D).
    "da_coral3": dict(
        lang="da", kind="hf_parquet", repo="CoRal-project/coral-v3",
        text=("text", "sentence", "transcription"), audio="audio",
        splits={
            "train": ["conversation/train-*.parquet", "read_aloud/train-*.parquet"],
            "valid": ["conversation/val-*.parquet", "read_aloud/val-*.parquet"],
            "test": ["conversation/test-*.parquet", "read_aloud/test-*.parquet"],
        },
        restricted=True,
    ),
    # YODAS-Granary Danish (cleaned YouTube Danish).
    "da_yodas_granary": dict(
        lang="da", kind="hf_parquet", repo="espnet/yodas-granary",
        text="text", audio="audio",
        splits={"train": ["data/da000/asr_only/*.parquet", "data/da000/ast/*.parquet"]},
        restricted=False,
    ),
    # Common Voice 17 Danish (~13 h).
    "da_cv17": dict(
        lang="da", kind="hf_parquet", repo="fixie-ai/common_voice_17_0",
        text="sentence", audio="audio",
        splits={
            "train": ["da/train/*/*.parquet"],
            "valid": ["da/validation/*/*.parquet"],
            "test": ["da/test/*/*.parquet"],
        },
        restricted=False,
    ),
    # FLEURS Danish (~12 h).
    "da_fleurs": dict(
        lang="da", kind="hf_parquet", repo="google/fleurs",
        text="raw_transcription", audio="audio",
        splits={
            "train": ["parquet-data/da_dk/train-*"],
            "valid": ["parquet-data/da_dk/validation-*"],
            "test": ["parquet-data/da_dk/test-*"],
        },
        restricted=False,
    ),
    # Alvenir Danish evaluation benchmark (eval only).
    "da_alvenir_eval": dict(
        lang="da", kind="hf_parquet", repo="alvenir/alvenir_asr_da_eval",
        text="sentence", audio="audio",
        splits={"test": ["oss/test-*.parquet", "wiki/test-*.parquet"]},
        restricted=False,
    ),

    # ========================= NORWEGIAN (~3,000 h) ==========================
    # NST Norwegian (~540 h, tar.gz + jsonl pairs on HF).
    "no_nst": dict(
        lang="no", kind="hf_tar", repo="NbAiLab/NST",
        tar_mode="paired_json", audio_key="file", text_key="text",
        splits={
            "train": ["data/train/nst_no_train_*.tar.gz", "data/train/nst_no_train_*.json"],
            "test": ["data/test/nst_no_test_*.tar.gz", "data/test/nst_no_test_*.json"],
        },
        restricted=False,
    ),
    # NPSC (~140 h manually transcribed parliament, Bokmal + Nynorsk, 16K mp3 tar.gz + jsonl pairs on HF).
    "no_npsc": dict(
        lang="no", kind="hf_tar", repo="NbAiLab/NPSC",
        tar_mode="npsc", audio_key="path", text_key="text",
        splits={
            "train": ["data/train/*_16K_mp3.tar.gz", "data/train/*.json"],
            "valid": ["data/eval/*_16K_mp3.tar.gz", "data/eval/*.json"],
            "test": ["data/test/*_16K_mp3.tar.gz", "data/test/*.json"],
        },
        restricted=False,
    ),
    # NB Samtale (~24 h conversational podcasts & live events, tar.gz + metadata jsonl on HF).
    "no_samtale": dict(
        lang="no", kind="hf_tar", repo="Sprakbanken/nb_samtale",
        tar_mode="samtale", audio_key="file_name", text_key="transcription",
        splits={
            "train": ["data/train_*.tar.gz", "data/train_metadata.jsonl"],
            "valid": ["data/validation_*.tar.gz", "data/validation_metadata.jsonl"],
            "test": ["data/test_*.tar.gz", "data/test_metadata.jsonl"],
        },
        restricted=False,
    ),
    # External: Stortinget Speech Corpus v1.0 (~5,000+ h CC0 direct tarball from Sprakbanken Norway).
    # Tier 2 cap: 2,400 h (total Norwegian ~3,100 h); pass --no_caps for full 5,000+ h.
    "no_ssc": dict(
        lang="no", kind="external_ssc",
        url="https://www.nb.no/sbfil/talegjenkjenning/ssc/ssc_v1_0.tar.gz",
        splits={"train": ["ssc_v1_0.tar.gz"]},
        max_hours=2400.0, restricted=False,
    ),
    # FLEURS Norwegian Bokmal (~12 h).
    "no_fleurs": dict(
        lang="no", kind="hf_parquet", repo="google/fleurs",
        text="raw_transcription", audio="audio",
        splits={
            "train": ["parquet-data/nb_no/train-*"],
            "valid": ["parquet-data/nb_no/validation-*"],
            "test": ["parquet-data/nb_no/test-*"],
        },
        restricted=False,
    ),

    # ========================== FINNISH (~3,000 h) ===========================
    # YODAS-Granary Finnish (28 shards, cleaned YouTube Finnish).
    "fi_yodas_granary": dict(
        lang="fi", kind="hf_parquet", repo="espnet/yodas-granary",
        text="text", audio="audio",
        splits={"train": ["data/fi000/asr_only/*.parquet", "data/fi000/ast/*.parquet"]},
        restricted=False,
    ),
    # Eduskunta ASR (~420 h). Audio is only in the Arrow files; the repo's parquet files have empty audio bytes.
    "fi_eduskunta_hf": dict(
        lang="fi", kind="hf_parquet", repo="samuli/eduskunta-asr",
        text="transcription", audio="audio",
        splits={"train": ["train/data-*.arrow"], "test": ["test/data-*.arrow"]},
        restricted=False,
    ),
    # VoxPopuli Finnish (~27 h EU Parliament).
    "fi_voxpopuli": dict(
        lang="fi", kind="hf_parquet", repo="facebook/voxpopuli",
        text=("normalized_text", "raw_text"), audio="audio",
        splits={
            "train": ["fi/train-*.parquet"],
            "valid": ["fi/validation-*.parquet"],
            "test": ["fi/test-*.parquet"],
        },
        restricted=False,
    ),
    # Common Voice 17 Finnish (~16 h).
    "fi_cv17": dict(
        lang="fi", kind="hf_parquet", repo="fixie-ai/common_voice_17_0",
        text="sentence", audio="audio",
        splits={
            "train": ["fi/train/*/*.parquet"],
            "valid": ["fi/validation/*/*.parquet"],
            "test": ["fi/test/*/*.parquet"],
        },
        restricted=False,
    ),
    # FLEURS Finnish (~12 h).
    "fi_fleurs": dict(
        lang="fi", kind="hf_parquet", repo="google/fleurs",
        text="raw_transcription", audio="audio",
        splits={
            "train": ["parquet-data/fi_fi/train-*"],
            "valid": ["parquet-data/fi_fi/validation-*"],
            "test": ["parquet-data/fi_fi/test-*"],
        },
        restricted=False,
    ),
    # External: Aalto Finnish Parliament ASR dev & eval (~1.1 GB direct zip from Zenodo, CC BY 4.0).
    "fi_parl_eval": dict(
        lang="fi", kind="external_fi_parl_eval",
        url="https://zenodo.org/records/4581941/files/fi-parl-asr-dev-eval.zip?download=1",
        splits={"valid": ["dev"], "test": ["eval"]},
        restricted=False,
    ),
    # External (Kielipankki): Full Aalto Finnish Parliament ASR 2008-2020 (~3,130 h, PUB).
    # Place downloaded/unpacked Kielipankki files under `<external_dir>/fi_parl_kielipankki`.
    "fi_parl_kielipankki": dict(
        lang="fi", kind="external_local", subdir="fi_parl_kielipankki",
        splits={"train": ["*"]}, max_hours=2200.0, restricted=False,
    ),
    # External (Kielipankki ACA, research-only): Lahjoita puhetta (~1,600 h transcribed colloquial Finnish).
    # Place downloaded/unpacked Kielipankki files under `<external_dir>/fi_lahjoita`.
    "fi_lahjoita": dict(
        lang="fi", kind="external_local", subdir="fi_lahjoita",
        splits={"train": ["*"]}, restricted=True,
    ),
}

DEFAULT_SOURCES = [k for k, v in SOURCES.items() if v.get("default", True)]
SCHEMA = pa.schema([
    ("audio", pa.binary()),
    ("text", pa.string()),
    ("duration", pa.float32()),
    ("source", pa.string()),
])


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------
def decode_audio_bytes(b: bytes, ext_hint: str = "") -> np.ndarray:
    """Decode audio bytes to mono 16 kHz float32. Falls back to ffmpeg for exotic codecs."""
    try:
        x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if sr != SR:
            x = soxr.resample(x, sr, SR, quality="HQ")
        return x
    except Exception:
        if not shutil.which("ffmpeg"):
            raise
        cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
        if ext_hint:
            # Let ffmpeg auto-probe from pipe
            pass
        cmd += ["-i", "pipe:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
        proc = subprocess.run(cmd, input=b, capture_output=True, check=True)
        return np.frombuffer(proc.stdout, dtype=np.float32)


def decode_audio_file(path: str) -> np.ndarray:
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if sr != SR:
            x = soxr.resample(x, sr, SR, quality="HQ")
        return x
    except Exception:
        if not shutil.which("ffmpeg"):
            raise
        cmd = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=True)
        return np.frombuffer(proc.stdout, dtype=np.float32)


def encode_flac(x: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1.0, 1.0), SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def encode_opus(x: np.ndarray, kbps: int) -> bytes:
    """16 kHz mono Ogg/Opus via PyAV. Complexity 5 is ~10x faster than libsndfile's encoder at similar fidelity."""
    buf = io.BytesIO()
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    # Default 1 s pages put short clips in a single Ogg page, which libsndfile rejects or decodes to a wrong length.
    with av.open(buf, "w", format="ogg", options={"page_duration": "200000"}) as out:
        stream = out.add_stream("libopus", rate=SR, layout="mono", options={"compression_level": "5"})
        stream.codec_context.bit_rate = kbps * 1000
        frame = av.AudioFrame.from_ndarray(pcm[None], format="s16", layout="mono")
        frame.sample_rate = SR
        out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    return buf.getvalue()


def encode_audio(x: np.ndarray, opus_kbps: int) -> bytes:
    return encode_opus(x, opus_kbps) if opus_kbps > 0 else encode_flac(x)


def split_kbps(args, split: str) -> int:
    """Only train audio is lossy; valid/test stay FLAC so scores reflect uncompressed audio."""
    return args.opus_kbps if split == "train" else 0


def extract_audio_array(audio_obj) -> np.ndarray | None:
    """Handle HF Parquet audio structs: {'bytes': ..., 'path': ...} or {'array': ..., 'sampling_rate': ...}."""
    if not isinstance(audio_obj, dict):
        return None
    b = audio_obj.get("bytes")
    if b:
        return decode_audio_bytes(b, os.path.splitext(audio_obj.get("path") or "")[1])
    arr = audio_obj.get("array")
    if arr is not None:
        x = np.asarray(arr, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=-1)
        sr = int(audio_obj.get("sampling_rate") or SR)
        if sr != SR:
            x = soxr.resample(x, sr, SR, quality="HQ")
        return x
    p = audio_obj.get("path")
    if p and os.path.isfile(p):
        return decode_audio_file(p)
    return None


def pick_col(schema_names: list[str], spec: str | tuple[str, ...]) -> str:
    candidates = (spec,) if isinstance(spec, str) else spec
    for c in candidates:
        if c in schema_names:
            return c
    raise KeyError(f"none of {candidates} found in columns {schema_names}")


# ---------------------------------------------------------------------------
# Transcript sidecar logging (so build_vocab.py works after --delete_prepared)
# ---------------------------------------------------------------------------
def append_transcripts(out_dir: str, split: str, source: str, texts: list[str]) -> None:
    if split != "train" or not texts:
        return
    tdir = os.path.join(out_dir, "transcripts", split)
    os.makedirs(tdir, exist_ok=True)
    path = os.path.join(tdir, f"{source}.txt.gz")
    with gzip.open(path, "at", encoding="utf-8") as fh:
        for t in texts:
            fh.write(t + "\n")


# ---------------------------------------------------------------------------
# Done-shard ledger (tracks completed shards even after local .parquet deletion)
# ---------------------------------------------------------------------------
def load_done(out_dir: str) -> dict:
    p = os.path.join(out_dir, "done_shards.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


def save_done(out_dir: str, done: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "done_shards.json")
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(done, f, indent=1)
    os.replace(tmp, p)


def shard_key(split: str, source: str, shard_name: str) -> str:
    return f"{split}/{source}/{shard_name}"


def load_converted(stats_path: str, out_path: str) -> dict:
    """Result of a shard converted by an interrupted run, including its texts for the transcript log."""
    with open(stats_path) as f:
        result = json.load(f)
    result["texts"] = pq.read_table(out_path, columns=["text"]).column("text").to_pylist()
    return result


def open_columnar(path: str):
    """Return (column names, fn(columns) -> iterator of small record batches) for a .parquet or .arrow file."""
    if path.endswith(".arrow"):
        reader = pa.ipc.open_stream(pa.memory_map(path))

        def batches(cols):
            for big in reader:
                for i in range(0, big.num_rows, 64):
                    yield big.slice(i, 64).select(cols)

        return reader.schema.names, batches
    meta = pq.ParquetFile(path)

    def row_groups(cols):
        # One row group per reader: a single iter_batches() call keeps most of the file in memory.
        for rg in range(meta.metadata.num_row_groups):
            with pq.ParquetFile(path) as pf:
                yield from pf.iter_batches(batch_size=64, row_groups=[rg], columns=cols)
            pa.default_memory_pool().release_unused()

    return meta.schema_arrow.names, row_groups


# ---------------------------------------------------------------------------
# Worker: convert one input HF Parquet/Arrow file -> one uniform Parquet shard
# ---------------------------------------------------------------------------
def job_memory_gb(path: str) -> float:
    """Rough peak memory of one worker: base plus about 2.2x its largest row group (measured)."""
    size = os.path.getsize(path) / 1e9
    if path.endswith(".parquet"):
        m = pq.ParquetFile(path).metadata
        groups = [sum(m.row_group(i).column(j).total_compressed_size for j in range(m.num_columns)) for i in range(m.num_row_groups)]
        return 1.3 + 2.2 * max(groups, default=0) / 1e9
    if path.endswith(".arrow"):  # memory-mapped
        return 1.2
    return 0.8 + 2.0 * size


def fit_workers(paths: list[str], workers: int, budget_gb: float) -> int:
    """Largest worker count whose heaviest possible mix of jobs stays inside budget_gb."""
    need = sorted((job_memory_gb(p) for p in paths if os.path.exists(p)), reverse=True)
    n, total = 0, 0.0
    for gb in need[:workers]:
        if n and total + gb > budget_gb:
            break
        n, total = n + 1, total + gb
    n = max(1, min(workers, len(paths)) if n == len(need) else n)
    if n < min(workers, len(paths)):
        print(f"[memory] using {n} workers (large input files)", flush=True)
    return n


def process_parquet_job(job: tuple) -> dict:
    (
        source, split, in_path, out_path, audio_spec, text_spec,
        rixvox_filter, min_dur, max_dur, delete_raw, opus_kbps,
    ) = job
    stats_path = out_path + ".stats.json"
    if os.path.exists(stats_path) and os.path.exists(out_path):
        return load_converted(stats_path, out_path)

    st = Counter()
    hours = 0.0
    kept_texts: list[str] = []
    tmp = out_path + ".tmp"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    writer = pq.ParquetWriter(tmp, SCHEMA, compression="none")
    rows = {k: [] for k in SCHEMA.names}

    def flush():
        if rows["audio"]:
            writer.write_table(pa.table(rows, schema=SCHEMA), row_group_size=ROW_GROUP)
            for v in rows.values():
                v.clear()

    avail, iter_batches = open_columnar(in_path)
    audio_col = pick_col(avail, audio_spec)
    text_col = pick_col(avail, text_spec)
    cols = [audio_col, text_col]
    extra_silence = rixvox_filter and ("is_silence" in avail)
    extra_lang = rixvox_filter and ("lang_prob_sv" in avail)
    if extra_silence:
        cols.append("is_silence")
    if extra_lang:
        cols.append("lang_prob_sv")

    for batch in iter_batches(cols):
        audios = batch.column(audio_col).to_pylist()
        texts = batch.column(text_col).to_pylist()
        silences = batch.column("is_silence").to_pylist() if extra_silence else [False] * len(audios)
        lprobs = batch.column("lang_prob_sv").to_pylist() if extra_lang else [1.0] * len(audios)

        for audio_obj, text, is_sil, lprob in zip(audios, texts, silences, lprobs):
            st["in"] += 1
            if is_sil or (lprob is not None and lprob < 0.7):
                st["skip_quality"] += 1
                continue
            norm = normalize_text(text or "")
            if norm is None:
                st["skip_text"] += 1
                continue
            try:
                x = extract_audio_array(audio_obj)
            except Exception:
                st["skip_decode"] += 1
                continue
            if x is None or len(x) == 0:
                st["skip_no_audio"] += 1
                continue
            dur = len(x) / SR
            if dur < min_dur or dur > max_dur:
                st["skip_duration"] += 1
                continue
            rows["audio"].append(encode_audio(x, opus_kbps))
            rows["text"].append(norm)
            rows["duration"].append(dur)
            rows["source"].append(source)
            kept_texts.append(norm)
            st["out"] += 1
            hours += dur / 3600
            if len(rows["audio"]) >= ROW_GROUP:
                flush()
    flush()
    writer.close()
    if st["out"] > 0:
        os.replace(tmp, out_path)
    else:
        os.remove(tmp)
    result = {
        "source": source, "split": split, "file": out_path,
        "shard_name": os.path.basename(out_path), "hours": hours,
        "texts": kept_texts, **st,
    }
    stats_only = {k: v for k, v in result.items() if k != "texts"}
    with open(stats_path, "w") as f:
        json.dump(stats_only, f)
    if delete_raw and os.path.exists(in_path):
        os.remove(in_path)
    return result


# ---------------------------------------------------------------------------
# Worker: convert one tar.gz + metadata jsonl shard (NbAiLab NST / NPSC / NB Samtale)
# ---------------------------------------------------------------------------
def _load_jsonl_map(json_paths: list[str], audio_key: str, text_key: str) -> dict[str, str]:
    """Build {basename_stem: transcript} lookup from one or more JSONL files."""
    mapping = {}
    for jp in json_paths:
        with open(jp, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ak = rec.get(audio_key)
                txt = rec.get(text_key)
                if not ak or not txt:
                    continue
                base = os.path.basename(str(ak).replace("\\", "/"))
                stem = os.path.splitext(base)[0]
                mapping[base] = txt
                mapping[stem] = txt
                if rec.get("pid"):  # NST archives name clips <pid>_<file>
                    mapping[f"{rec['pid']}_{stem}"] = txt
    return mapping


def process_tar_job(job: tuple) -> dict:
    source, split, tar_path, json_paths, out_path, audio_key, text_key, min_dur, max_dur, delete_raw, opus_kbps = job
    stats_path = out_path + ".stats.json"
    if os.path.exists(stats_path) and os.path.exists(out_path):
        return load_converted(stats_path, out_path)

    lookup = _load_jsonl_map(json_paths, audio_key, text_key)
    st = Counter()
    hours = 0.0
    kept_texts: list[str] = []
    tmp = out_path + ".tmp"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    writer = pq.ParquetWriter(tmp, SCHEMA, compression="none")
    rows = {k: [] for k in SCHEMA.names}

    def flush():
        if rows["audio"]:
            writer.write_table(pa.table(rows, schema=SCHEMA), row_group_size=ROW_GROUP)
            for v in rows.values():
                v.clear()

    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            ext = os.path.splitext(member.name)[1].lower()
            if ext not in AUDIO_EXTS:
                continue
            st["in"] += 1
            base = os.path.basename(member.name)
            stem = os.path.splitext(base)[0]
            raw_txt = lookup.get(base) or lookup.get(stem)
            norm = normalize_text(raw_txt or "")
            if norm is None:
                st["skip_text"] += 1
                continue
            fh = tf.extractfile(member)
            if fh is None:
                st["skip_no_audio"] += 1
                continue
            try:
                x = decode_audio_bytes(fh.read(), ext)
            except Exception:
                st["skip_decode"] += 1
                continue
            dur = len(x) / SR
            if dur < min_dur or dur > max_dur:
                st["skip_duration"] += 1
                continue
            rows["audio"].append(encode_audio(x, opus_kbps))
            rows["text"].append(norm)
            rows["duration"].append(dur)
            rows["source"].append(source)
            kept_texts.append(norm)
            st["out"] += 1
            hours += dur / 3600
            if len(rows["audio"]) >= ROW_GROUP:
                flush()
    flush()
    writer.close()
    if st["out"] > 0:
        os.replace(tmp, out_path)
    else:
        os.remove(tmp)
    result = {
        "source": source, "split": split, "file": out_path,
        "shard_name": os.path.basename(out_path), "hours": hours,
        "texts": kept_texts, **st,
    }
    stats_only = {k: v for k, v in result.items() if k != "texts"}
    with open(stats_path, "w") as f:
        json.dump(stats_only, f)
    if delete_raw and os.path.exists(tar_path):
        os.remove(tar_path)
    return result


# ---------------------------------------------------------------------------
# Generic streaming shard writer for external archives (SSC, Zenodo, Kielipankki)
# ---------------------------------------------------------------------------
def _encode_file_pair(item: tuple) -> tuple[bytes, str, float] | tuple[None, str, float]:
    """Multiprocessing helper: (audio_path, raw_text, min_dur, max_dur, opus_kbps) -> (audio_bytes, norm_text, dur)."""
    audio_path, raw_text, min_dur, max_dur, opus_kbps = item
    norm = normalize_text(raw_text or "")
    if norm is None:
        return None, "skip_text", 0.0
    try:
        x = decode_audio_file(audio_path)
    except Exception:
        return None, "skip_decode", 0.0
    dur = len(x) / SR
    if dur < min_dur or dur > max_dur:
        return None, "skip_duration", 0.0
    return encode_audio(x, opus_kbps), norm, dur


def write_pairs_as_shards(
    source: str,
    split: str,
    pairs: list[tuple[str, str]],
    out_dir: str,
    workers: int,
    min_dur: float,
    max_dur: float,
    max_hours: float,
    done: dict,
    upload_cb,
    opus_kbps: int,
) -> list[dict]:
    """Convert a list of (audio_path, raw_text) pairs in parallel into SHARD_TARGET_ROWS Parquet shards."""
    results = []
    cum_hours = 0.0
    for shard_idx in range(0, len(pairs), SHARD_TARGET_ROWS):
        if max_hours > 0 and cum_hours >= max_hours:
            print(f"[cap] {source}/{split}: reached {cum_hours:.1f}h / {max_hours:.1f}h cap, stopping.", flush=True)
            break
        shard_name = f"shard_{shard_idx // SHARD_TARGET_ROWS:05d}.parquet"
        sk = shard_key(split, source, shard_name)
        if sk in done:
            cum_hours += done[sk].get("hours", 0.0)
            results.append(done[sk])
            continue
        chunk = [(ap, txt, min_dur, max_dur, opus_kbps) for ap, txt in pairs[shard_idx : shard_idx + SHARD_TARGET_ROWS]]
        st = Counter()
        hours = 0.0
        kept_texts: list[str] = []
        out_path = os.path.join(out_dir, split, source, shard_name)
        tmp = out_path + ".tmp"
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        writer = pq.ParquetWriter(tmp, SCHEMA, compression="none")
        rows = {k: [] for k in SCHEMA.names}

        def flush():
            if rows["audio"]:
                writer.write_table(pa.table(rows, schema=SCHEMA), row_group_size=ROW_GROUP)
                for v in rows.values():
                    v.clear()

        n_shards = (len(pairs) + SHARD_TARGET_ROWS - 1) // SHARD_TARGET_ROWS
        shard_num = shard_idx // SHARD_TARGET_ROWS + 1
        with Pool(workers) as pool:
            pbar = tqdm(
                pool.imap_unordered(_encode_file_pair, chunk, chunksize=16),
                total=len(chunk),
                desc=f"encode {source}/{split} {shard_num}/{n_shards}",
                unit="utt",
                dynamic_ncols=True,
            )
            for flac_b, txt_or_err, dur in pbar:
                st["in"] += 1
                if flac_b is None:
                    st[txt_or_err] += 1
                    continue
                rows["audio"].append(flac_b)
                rows["text"].append(txt_or_err)
                rows["duration"].append(dur)
                rows["source"].append(source)
                kept_texts.append(txt_or_err)
                st["out"] += 1
                hours += dur / 3600
                if st["out"] % 256 == 0:
                    pbar.set_postfix(h=f"{cum_hours + hours:.1f}", drop=st["in"] - st["out"])
                if len(rows["audio"]) >= ROW_GROUP:
                    flush()
        flush()
        writer.close()
        if st["out"] > 0:
            os.replace(tmp, out_path)
            append_transcripts(out_dir, split, source, kept_texts)
        else:
            os.remove(tmp)
        rec = {
            "source": source, "split": split, "file": out_path,
            "shard_name": shard_name, "hours": hours, **st,
        }
        with open(out_path + ".stats.json", "w") as f:
            json.dump(rec, f)
        done[sk] = rec
        save_done(out_dir, done)
        results.append(rec)
        cum_hours += hours
        print(f"  [{source}/{split}] {shard_name}: {hours:.1f}h (cum {cum_hours:.1f}h)", flush=True)
        if upload_cb and st["out"] > 0:
            upload_cb(source, split, [out_path])
    return results


# ---------------------------------------------------------------------------
# External archive helpers (aria2c / curl, Kaldi / ELAN / JSONL / TSV / TXT parsers)
# ---------------------------------------------------------------------------
def download_url(url: str, dest_path: str) -> None:
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        return
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp = dest_path + ".part"
    if shutil.which("aria2c"):
        cmd = [
            "aria2c", "-x", "16", "-s", "16", "-k", "1M", "--continue=true",
            "--file-allocation=none", "-d", os.path.dirname(tmp), "-o", os.path.basename(tmp), url,
        ]
    else:
        cmd = ["curl", "-L", "-C", "-", "-o", tmp, url]
    print(f"[download-ext] {url} -> {dest_path}", flush=True)
    subprocess.run(cmd, check=True)
    os.replace(tmp, dest_path)


def _parse_eaf_text(eaf_path: str) -> str:
    """Extract concatenated orthographic transcript from a Kielipankki/ELAN .eaf XML file."""
    tree = ET.parse(eaf_path)
    root = tree.getroot()
    parts = []
    for elem in root.iter("ANNOTATION_VALUE"):
        if elem.text and elem.text.strip():
            parts.append(elem.text.strip())
    return " ".join(parts)


# Stortinget (SSC) session days used by the NPSC eval/test sets: never train on them.
SSC_HELDOUT_DATES = {
    "2017-02-07", "2017-02-09", "2017-11-22", "2017-12-19", "2018-01-09",
    "2018-02-01", "2018-03-07", "2018-05-30", "2018-06-11",
}
SSC_MIN_AGREEMENT = 0.8
_SSC_FILLER = re.compile(r"e{2,}|e*h+m*|m+")


def _ssc_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[^\W\d_]+", text.lower()) if not _SSC_FILLER.fullmatch(w)]


def discover_ssc_pairs(data_dir: str) -> list[tuple[str, str]]:
    """Stortinget Speech Corpus: machine transcripts in Bokmal and Nynorsk plus the official proceedings.

    Keeps the variant sharing most word bigrams with that day's proceedings, if the share is at least
    SSC_MIN_AGREEMENT. Fillers are removed. The order is a fixed shuffle, so an hour cap covers all years.
    """
    audio = {}
    for dirpath, _, filenames in os.walk(os.path.join(data_dir, "audio")):
        for fn in filenames:
            audio[os.path.splitext(fn)[0]] = os.path.join(dirpath, fn)
    pairs, st = [], Counter()
    for meta_p in sorted(glob.glob(os.path.join(data_dir, "transcriptions", "json", "*.json"))):
        proceedings: dict[str, set] = {}
        with open(meta_p, encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec["date"] in SSC_HELDOUT_DATES:
                    st["heldout"] += 1
                    continue
                ap = audio.get(rec["file"])
                if ap is None:
                    st["no_audio"] += 1
                    continue
                pf = rec["proceedingsfile"]
                if pf not in proceedings:
                    pp = os.path.join(data_dir, "proceedings", pf or "")
                    w = []
                    if os.path.isfile(pp):
                        with open(pp, encoding="utf-8", errors="replace") as g:
                            w = _ssc_words(g.read())
                    proceedings[pf] = set(zip(w, w[1:]))
                best, best_score = None, 0.0
                for k in ("text_bm", "text_nn"):
                    w = _ssc_words(rec.get(k) or "")
                    if len(w) < 3:
                        continue
                    score = sum(b in proceedings[pf] for b in zip(w, w[1:])) / (len(w) - 1)
                    if score > best_score:
                        best, best_score = " ".join(w), score
                if best is None or best_score < SSC_MIN_AGREEMENT:
                    st["low_agreement"] += 1
                    continue
                pairs.append((ap, best))
    st["kept"] = len(pairs)
    print(f"[ssc] {dict(st)}", flush=True)
    random.Random(0).shuffle(pairs)
    return pairs


def discover_local_audio_text_pairs(root_dir: str) -> list[tuple[str, str]]:
    """Auto-discover (audio_path, transcript) pairs in an unpacked external corpus directory.

    Supports:
      1. Kaldi format (`wav.scp` + `text`, optionally `segments` — used by Aalto Finnish Parliament ASR).
      2. JSONL / JSON manifests (`audio` / `path` / `file_name` + `text` / `transcription` / `sentence`).
      3. TSV / CSV manifests (`path`/`file` + `text`/`transcription`/`sentence`).
      4. Paired sidecar files (`foo.wav` / `foo.flac` + `foo.txt` or `foo.eaf` — used by Lahjoita puhetta).
    """
    pairs: list[tuple[str, str]] = []
    if not os.path.isdir(root_dir):
        return pairs

    # 0. Stortinget Speech Corpus
    ssc_dir = os.path.join(root_dir, "data")
    if os.path.isdir(os.path.join(ssc_dir, "transcriptions", "json")) and os.path.isdir(os.path.join(ssc_dir, "proceedings")):
        return discover_ssc_pairs(ssc_dir)

    # 1. Kaldi-style directories (wav.scp + text, without sub-file segments)
    for wav_scp in glob.glob(os.path.join(root_dir, "**", "wav.scp"), recursive=True):
        d = os.path.dirname(wav_scp)
        text_p = os.path.join(d, "text")
        if not os.path.isfile(text_p) or os.path.isfile(os.path.join(d, "segments")):
            continue
        wavs = {}
        with open(wav_scp, encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.strip().split(None, 1)
                if len(parts) == 2:
                    utt_id, path_or_cmd = parts
                    if not path_or_cmd.endswith("|"):
                        ap = path_or_cmd if os.path.isabs(path_or_cmd) else os.path.join(d, path_or_cmd)
                        if not os.path.isfile(ap):
                            ap = os.path.join(root_dir, path_or_cmd)
                        if os.path.isfile(ap):
                            wavs[utt_id] = ap
        with open(text_p, encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.strip().split(None, 1)
                if len(parts) == 2 and parts[0] in wavs:
                    pairs.append((wavs[parts[0]], parts[1]))
    if pairs:
        return pairs

    # Index all audio files under root_dir by basename & stem
    audio_by_rel, audio_by_base, audio_by_stem = {}, {}, {}
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in AUDIO_EXTS:
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, root_dir)
                audio_by_rel[rel] = full
                audio_by_base[fn] = full
                audio_by_stem[os.path.splitext(fn)[0]] = full

    # 2. Paired .txt / .eaf sidecar files
    for stem, ap in audio_by_stem.items():
        base_no_ext = os.path.splitext(ap)[0]
        if os.path.isfile(base_no_ext + ".txt"):
            with open(base_no_ext + ".txt", encoding="utf-8", errors="replace") as f:
                pairs.append((ap, f.read().strip()))
        elif os.path.isfile(base_no_ext + ".eaf"):
            try:
                pairs.append((ap, _parse_eaf_text(base_no_ext + ".eaf")))
            except Exception:
                pass
    if pairs:
        return pairs

    # 3. JSONL / TSV metadata files
    for meta_p in glob.glob(os.path.join(root_dir, "**", "*.jsonl"), recursive=True) + glob.glob(
        os.path.join(root_dir, "**", "*.json"), recursive=True
    ):
        try:
            with open(meta_p, encoding="utf-8", errors="replace") as f:
                first = f.read(1)
                f.seek(0)
                records = json.load(f) if first == "[" else [json.loads(ln) for ln in f if ln.strip()]
            for rec in records:
                if not isinstance(rec, dict):
                    continue
                ak = next((rec[k] for k in ("audio", "audio_filepath", "path", "file", "file_name", "wav") if rec.get(k)), None)
                tk = next((rec[k] for k in ("text", "transcription", "sentence", "transcript") if rec.get(k)), None)
                if not ak or not tk:
                    continue
                ak_s = str(ak).replace("\\", "/")
                ap = (
                    audio_by_rel.get(ak_s)
                    or audio_by_base.get(os.path.basename(ak_s))
                    or audio_by_stem.get(os.path.splitext(os.path.basename(ak_s))[0])
                )
                if ap:
                    pairs.append((ap, str(tk)))
        except Exception:
            continue
    if pairs:
        return pairs

    for tsv_p in glob.glob(os.path.join(root_dir, "**", "*.tsv"), recursive=True):
        with open(tsv_p, encoding="utf-8", errors="replace") as f:
            header = f.readline().rstrip("\n").split("\t")
            a_idx = next((i for i, h in enumerate(header) if h.lower() in {"path", "file", "audio", "filename", "wav"}), 0)
            t_idx = next((i for i, h in enumerate(header) if h.lower() in {"text", "transcription", "sentence", "transcript"}), 1)
            for ln in f:
                cols = ln.rstrip("\n").split("\t")
                if len(cols) <= max(a_idx, t_idx):
                    continue
                ak_s = cols[a_idx].strip()
                ap = (
                    audio_by_rel.get(ak_s)
                    or audio_by_base.get(os.path.basename(ak_s))
                    or audio_by_stem.get(os.path.splitext(os.path.basename(ak_s))[0])
                )
                if ap:
                    pairs.append((ap, cols[t_idx].strip()))
    return pairs


# ---------------------------------------------------------------------------
# Shard consolidation (merges small parquet shards into ~target_shard_gb files
# to stay well below Berzelius's /proj file-count / inode quota)
# ---------------------------------------------------------------------------
def consolidate_shards(
    out_paths: list[str], out_dir: str, split: str, source: str, target_gb: float, batch_tag: str
) -> list[str]:
    """Stream-merge small Parquet shards into ~target_gb Parquet files (zero audio re-encoding)."""
    valid = [p for p in out_paths if os.path.exists(p)]
    if target_gb <= 0 or len(valid) <= 1:
        return valid
    target_bytes = int(target_gb * (1024**3))
    total_bytes = sum(os.path.getsize(p) for p in valid)
    if total_bytes <= target_bytes and len(valid) == 1:
        return valid

    merged_paths: list[str] = []
    part_idx = 0
    cur_bytes = 0
    writer = None
    cur_tmp = cur_out = ""

    def close_cur():
        nonlocal writer
        if writer is not None:
            writer.close()
            os.replace(cur_tmp, cur_out)
            merged_paths.append(cur_out)
            writer = None

    def open_next():
        nonlocal part_idx, cur_bytes, writer, cur_tmp, cur_out
        cur_out = os.path.join(out_dir, split, source, f"pack_{batch_tag}_{part_idx:03d}.parquet")
        cur_tmp = cur_out + ".tmp"
        os.makedirs(os.path.dirname(cur_out), exist_ok=True)
        writer = pq.ParquetWriter(cur_tmp, SCHEMA, compression="none")
        cur_bytes = 0
        part_idx += 1

    for p in tqdm(sorted(valid), desc=f"pack {source}/{split}", unit="shard", dynamic_ncols=True, leave=False):
        fsize = os.path.getsize(p)
        if writer is None:
            open_next()
        elif cur_bytes > 0 and cur_bytes + fsize > target_bytes:
            close_cur()
            open_next()
        pf = pq.ParquetFile(p)
        for rg in range(pf.metadata.num_row_groups):
            writer.write_table(pf.read_row_group(rg), row_group_size=ROW_GROUP)
        cur_bytes += fsize
        os.remove(p)
        sp = p + ".stats.json"
        if os.path.exists(sp):
            os.remove(sp)
    close_cur()
    print(
        f"  [pack] {source}/{split}: merged {len(valid)} shards -> {len(merged_paths)} file(s) "
        f"(~{total_bytes / (1024**3):.2f} GB)",
        flush=True,
    )
    return merged_paths


# ---------------------------------------------------------------------------
# Upload / Rsync + Cleanup (keeps CCX63 disk usage bounded!)
# ---------------------------------------------------------------------------
def batch_tag(names: list[str]) -> str:
    """Stable id for a batch of input shards.

    Unique across resumed runs (a positional index restarts at 0 and would overwrite earlier packs), but identical
    when the same unfinished batch is retried, so a retry replaces its own partial output.
    """
    return hashlib.sha1("\n".join(sorted(names)).encode()).hexdigest()[:12]


def make_uploader(args, cfg: dict):
    restricted = cfg.get("restricted", False)
    want_hf = bool(args.upload_repo)
    if want_hf and restricted and not args.allow_restricted_upload:
        print(
            f"[upload] !! skipping HF upload for restricted source (pass --allow_restricted_upload ONLY if "
            f"'{args.upload_repo}' is a PRIVATE repo)",
            flush=True,
        )
        want_hf = False

    api = None
    if want_hf:
        from huggingface_hub import HfApi
        api = HfApi()

    def upload_batch(source: str, split: str, out_paths: list[str]):
        if not out_paths:
            return
        if want_hf and api is not None:
            # Stage symlinks into a tiny temp dir so upload_folder commits only this batch
            stage = os.path.join(args.out_dir, ".upload_stage", split, source)
            if os.path.exists(stage):
                shutil.rmtree(stage)
            os.makedirs(stage, exist_ok=True)
            for p in out_paths:
                if os.path.exists(p):
                    dst = os.path.join(stage, os.path.basename(p))
                    try:
                        os.link(os.path.abspath(p), dst)
                    except OSError:
                        shutil.copy2(p, dst)
            print(f"[hf-upload] {source}/{split}: {len(out_paths)} shards -> {args.upload_repo}", flush=True)
            api.upload_folder(
                repo_id=args.upload_repo,
                repo_type="dataset",
                folder_path=stage,
                path_in_repo=f"{split}/{source}",
                commit_message=f"Add {len(out_paths)} shards for {split}/{source}",
            )
            shutil.rmtree(stage)

        if args.rsync_dest:
            src_dir = os.path.join(args.out_dir, split, source) + "/"
            dst_dir = f"{args.rsync_dest.rstrip('/')}/{split}/{source}/"
            print(f"[rsync] {source}/{split}: {len(out_paths)} shards -> {dst_dir}", flush=True)
            subprocess.run(["rsync", "-av", "--mkpath", "--partial", "--include=*.parquet", "--exclude=*", src_dir, dst_dir], check=True)

        if args.delete_prepared and (want_hf or args.rsync_dest):
            for p in out_paths:
                if os.path.exists(p):
                    os.remove(p)

    return upload_batch


# ---------------------------------------------------------------------------
# Per-kind orchestration
# ---------------------------------------------------------------------------
def run_hf_parquet_source(source: str, cfg: dict, args, done: dict) -> list[dict]:
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    rev = cfg.get("revision")
    all_remote = api.list_repo_files(cfg["repo"], repo_type="dataset", revision=rev)
    upload_cb = make_uploader(args, cfg)
    results = []

    for split in args.splits:
        patterns = cfg["splits"].get(split, [])
        if not patterns:
            continue
        matched = sorted(set(f for f in all_remote if f.endswith((".parquet", ".arrow")) and any(fnmatch.fnmatch(f, p) for p in patterns)))
        if not matched:
            raise RuntimeError(f"no files in {cfg['repo']} match {patterns} (split {split})")
        if split == "train" and not args.no_caps and cfg.get("max_shards"):
            matched = matched[: cfg["max_shards"]]
        if args.max_files_per_source:
            matched = matched[: args.max_files_per_source]

        # Build unique output shard names (handle identically named files in nested dirs like LibriSpeech/CV17)
        pending = []
        for idx, rf in enumerate(matched):
            safe_name = rf.replace("/", "__")
            if not safe_name.endswith(".parquet"):
                safe_name += ".parquet"
            sk = shard_key(split, source, safe_name)
            if sk in done:
                results.append(done[sk])
            else:
                pending.append((rf, safe_name))

        if not pending:
            print(f"[skip] {source}/{split}: all {len(matched)} shards already done.", flush=True)
            continue

        print(f"[source] {source}/{split}: {len(pending)}/{len(matched)} shards pending from {cfg['repo']}", flush=True)
        raw_root = os.path.join(args.raw_dir, source)

        for b0 in range(0, len(pending), args.batch_files):
            batch = pending[b0 : b0 + args.batch_files]
            rel_files = [rf for rf, _ in batch]
            if not args.skip_download:
                print(
                    f"[download] {source}/{split} batch {b0 // args.batch_files + 1}/"
                    f"{(len(pending) + args.batch_files - 1) // args.batch_files} ({len(rel_files)} files)",
                    flush=True,
                )
                snapshot_download(
                    repo_id=cfg["repo"], repo_type="dataset", revision=rev,
                    allow_patterns=rel_files, local_dir=raw_root,
                    max_workers=args.download_workers,
                )

            jobs = []
            for rf, safe_name in batch:
                in_path = os.path.join(raw_root, rf)
                if not os.path.exists(in_path):
                    continue
                out_path = os.path.join(args.out_dir, split, source, safe_name)
                jobs.append((
                    source, split, in_path, out_path,
                    cfg.get("audio", "audio"), cfg["text"],
                    cfg.get("rixvox_filter", False),
                    args.min_dur, args.max_dur, args.delete_raw, split_kbps(args, split),
                ))
            jobs.sort(key=lambda j: -os.path.getsize(j[2]) if os.path.exists(j[2]) else 0)
            if not jobs:
                continue

            batch_num = b0 // args.batch_files + 1
            n_batches = (len(pending) + args.batch_files - 1) // args.batch_files
            batch_out_paths = []
            batch_texts = []
            with Pool(fit_workers([j[2] for j in jobs], args.workers, args.memory_gb)) as pool:
                pbar = tqdm(
                    pool.imap_unordered(process_parquet_job, jobs),
                    total=len(jobs),
                    desc=f"convert {source}/{split} b{batch_num}/{n_batches}",
                    unit="shard",
                    dynamic_ncols=True,
                )
                for r in pbar:
                    txts = r.pop("texts", [])
                    batch_texts.extend(txts)
                    sk = shard_key(split, source, r["shard_name"])
                    done[sk] = r
                    results.append(r)
                    if r.get("out", 0) > 0:
                        batch_out_paths.append(r["file"])
                    bh = sum(x["hours"] for x in results if x["source"] == source and x["split"] == split)
                    pbar.set_postfix(h=f"{bh:.1f}")

            batch_out_paths = consolidate_shards(
                batch_out_paths, args.out_dir, split, source, args.target_shard_gb, batch_tag([n for _, n in batch])
            )
            upload_cb(source, split, batch_out_paths)
            append_transcripts(args.out_dir, split, source, batch_texts)
            save_done(args.out_dir, done)
    return results


def run_hf_tar_source(source: str, cfg: dict, args, done: dict) -> list[dict]:
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    all_remote = api.list_repo_files(cfg["repo"], repo_type="dataset")
    upload_cb = make_uploader(args, cfg)
    results = []
    raw_root = os.path.join(args.raw_dir, source)

    for split in args.splits:
        patterns = cfg["splits"].get(split, [])
        if not patterns:
            continue
        matched = sorted(set(f for f in all_remote if any(fnmatch.fnmatch(f, p) for p in patterns)))
        tars = [f for f in matched if f.endswith(".tar.gz")]
        if not tars:
            raise RuntimeError(f"no files in {cfg['repo']} match {patterns} (split {split})")
        jsons = [f for f in matched if f.endswith(".json") or f.endswith(".jsonl")]
        if args.max_files_per_source:
            tars = tars[: args.max_files_per_source]

        pending_tars = []
        for tf in tars:
            safe_name = os.path.splitext(os.path.splitext(tf.replace("/", "__"))[0])[0] + ".parquet"
            sk = shard_key(split, source, safe_name)
            if sk in done and done[sk].get("out", 0) > 0:  # redo archives that yielded nothing
                results.append(done[sk])
            else:
                pending_tars.append((tf, safe_name))

        if not pending_tars:
            print(f"[skip] {source}/{split}: all {len(tars)} tar shards already done.", flush=True)
            continue

        # Download metadata json/jsonl files first (tiny)
        if not args.skip_download and jsons:
            snapshot_download(
                repo_id=cfg["repo"], repo_type="dataset",
                allow_patterns=jsons, local_dir=raw_root, max_workers=args.download_workers,
            )
        local_jsons = [os.path.join(raw_root, j) for j in jsons if os.path.exists(os.path.join(raw_root, j))]

        for b0 in range(0, len(pending_tars), args.batch_files):
            batch = pending_tars[b0 : b0 + args.batch_files]
            if not args.skip_download:
                snapshot_download(
                    repo_id=cfg["repo"], repo_type="dataset",
                    allow_patterns=[tf for tf, _ in batch], local_dir=raw_root,
                    max_workers=args.download_workers,
                )
            jobs = []
            for tf, safe_name in batch:
                tar_path = os.path.join(raw_root, tf)
                if not os.path.exists(tar_path):
                    continue
                if cfg["tar_mode"] == "paired_json":
                    jp = tar_path[:-len(".tar.gz")] + ".json"
                    jlist = [jp] if os.path.exists(jp) else local_jsons
                elif cfg["tar_mode"] == "npsc":
                    jp = re.sub(r"_16K_mp3\.tar\.gz$", ".json", tar_path)
                    jlist = [jp] if os.path.exists(jp) else local_jsons
                else:
                    jlist = local_jsons
                out_path = os.path.join(args.out_dir, split, source, safe_name)
                jobs.append((
                    source, split, tar_path, jlist, out_path,
                    cfg["audio_key"], cfg["text_key"],
                    args.min_dur, args.max_dur, args.delete_raw, split_kbps(args, split),
                ))
            if not jobs:
                continue

            batch_num = b0 // args.batch_files + 1
            n_batches = (len(pending_tars) + args.batch_files - 1) // args.batch_files
            batch_out_paths, batch_texts = [], []
            with Pool(min(args.workers, len(jobs))) as pool:
                pbar = tqdm(
                    pool.imap_unordered(process_tar_job, jobs),
                    total=len(jobs),
                    desc=f"convert-tar {source}/{split} b{batch_num}/{n_batches}",
                    unit="tar",
                    dynamic_ncols=True,
                )
                for r in pbar:
                    batch_texts.extend(r.pop("texts", []))
                    done[shard_key(split, source, r["shard_name"])] = r
                    results.append(r)
                    if r.get("out", 0) > 0:
                        batch_out_paths.append(r["file"])
                    bh = sum(x["hours"] for x in results if x["source"] == source and x["split"] == split)
                    pbar.set_postfix(h=f"{bh:.1f}")
            batch_out_paths = consolidate_shards(
                batch_out_paths, args.out_dir, split, source, args.target_shard_gb, batch_tag([n for _, n in batch])
            )
            upload_cb(source, split, batch_out_paths)
            append_transcripts(args.out_dir, split, source, batch_texts)
            save_done(args.out_dir, done)
    return results


def run_external_ssc(source: str, cfg: dict, args, done: dict) -> list[dict]:
    if "train" not in args.splits:
        return []
    raw_dir = os.path.join(args.raw_dir, source)
    tar_path = os.path.join(raw_dir, "ssc_v1_0.tar.gz")
    unpack_dir = os.path.join(raw_dir, "unpacked")
    if not args.skip_download and not os.path.isdir(unpack_dir):
        download_url(cfg["url"], tar_path)
    if not os.path.isdir(unpack_dir) and os.path.exists(tar_path):
        print(f"[extract] {tar_path} -> {unpack_dir}", flush=True)
        os.makedirs(unpack_dir, exist_ok=True)
        subprocess.run(["tar", "-xzf", tar_path, "-C", unpack_dir], check=True)
        if args.delete_raw:
            os.remove(tar_path)
    pairs = discover_local_audio_text_pairs(unpack_dir)
    print(f"[external] {source}: discovered {len(pairs)} audio-text pairs", flush=True)
    max_h = 0.0 if args.no_caps else float(cfg.get("max_hours", 0.0))
    upload_cb = make_uploader(args, cfg)
    res = write_pairs_as_shards(
        source, "train", pairs, args.out_dir, args.workers,
        args.min_dur, args.max_dur, max_h, done, upload_cb, split_kbps(args, "train"),
    )
    if args.delete_raw and os.path.isdir(unpack_dir):
        shutil.rmtree(unpack_dir)
    return res


def run_external_fi_parl_eval(source: str, cfg: dict, args, done: dict) -> list[dict]:
    raw_dir = os.path.join(args.raw_dir, source)
    zip_path = os.path.join(raw_dir, "fi-parl-asr-dev-eval.zip")
    ext_zip = os.path.join(args.external_dir, "fi-parl-asr-dev-eval.zip")
    if os.path.isfile(ext_zip) and not os.path.isfile(zip_path):
        zip_path = ext_zip
    unpack_dir = os.path.join(raw_dir, "unpacked")
    if not args.skip_download and not os.path.isdir(unpack_dir) and not os.path.isfile(zip_path):
        download_url(cfg["url"], zip_path)
    if not os.path.isdir(unpack_dir) and os.path.exists(zip_path):
        os.makedirs(unpack_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(unpack_dir)
        if args.delete_raw:
            os.remove(zip_path)
    upload_cb = make_uploader(args, cfg)
    results = []
    for split, sub_hint in [("valid", "dev"), ("test", "eval")]:
        if split not in args.splits:
            continue
        candidates = [d for d in glob.glob(os.path.join(unpack_dir, "**", f"*{sub_hint}*"), recursive=True) if os.path.isdir(d)]
        target_dir = candidates[0] if candidates else unpack_dir
        pairs = discover_local_audio_text_pairs(target_dir)
        if pairs:
            results += write_pairs_as_shards(
                source, split, pairs, args.out_dir, args.workers,
                args.min_dur, args.max_dur, 0.0, done, upload_cb, split_kbps(args, split),
            )
    if args.delete_raw and os.path.isdir(unpack_dir):
        shutil.rmtree(unpack_dir)
    return results


def run_external_local(source: str, cfg: dict, args, done: dict) -> list[dict]:
    if "train" not in args.splits:
        return []
    local_dir = os.path.join(args.external_dir, cfg["subdir"])
    if not os.path.isdir(local_dir):
        print(
            f"[external] {source}: directory '{local_dir}' not found — download from Kielipankki and unpack there, "
            f"then re-run with `--sources {source}`.",
            flush=True,
        )
        return []
    pairs = discover_local_audio_text_pairs(local_dir)
    print(f"[external] {source}: discovered {len(pairs)} audio-text pairs in {local_dir}", flush=True)
    if not pairs:
        return []
    max_h = 0.0 if args.no_caps else float(cfg.get("max_hours", 0.0))
    upload_cb = make_uploader(args, cfg)
    return write_pairs_as_shards(
        source, "train", pairs, args.out_dir, args.workers,
        args.min_dur, args.max_dur, max_h, done, upload_cb, split_kbps(args, "train"),
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="data/prepared")
    ap.add_argument("--raw_dir", default="data/raw")
    ap.add_argument("--external_dir", default="data/external", help="directory for manual Kielipankki downloads")
    ap.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES, choices=list(SOURCES))
    ap.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--download_workers", type=int, default=16)
    ap.add_argument("--batch_files", type=int, default=48, help="max raw HF shards downloaded per batch (bounds NVMe usage)")
    ap.add_argument(
        "--target_shard_gb", type=float, default=4.0,
        help="pack converted shards into ~N GB parquet files to minimize HPC file count (0 = disable)",
    )
    ap.add_argument("--memory_gb", type=float, default=42.0, help="memory budget for conversion workers; fewer run if files are large")
    ap.add_argument("--opus_kbps", type=int, default=48, help="nominal VBR bitrate for train audio (0 = lossless FLAC)")
    ap.add_argument("--min_dur", type=float, default=0.5)
    ap.add_argument("--max_dur", type=float, default=30.0)
    ap.add_argument("--no_caps", action="store_true", help="ignore Tier 2 shard/hour caps (full Tier 3 scale)")
    ap.add_argument("--max_files_per_source", type=int, default=0, help="debug: only convert N files per split")
    ap.add_argument("--skip_download", action="store_true")
    ap.add_argument("--delete_raw", action="store_true", help="delete each raw file immediately after conversion")
    ap.add_argument("--upload_repo", default=None, help="HF dataset repo to upload prepared shards per batch (uses hf_xet)")
    ap.add_argument(
        "--allow_restricted_upload", action="store_true",
        help="also upload research-only/gated sources to --upload_repo (ONLY use with a PRIVATE repo!)",
    )
    ap.add_argument("--rsync_dest", default=None, help="optional rsync target, e.g. user@berzelius.nsc.liu.se:/proj/.../prepared")
    ap.add_argument("--delete_prepared", action="store_true", help="delete local prepared parquet shards after successful upload/rsync")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    done = load_done(args.out_dir)
    all_results = []
    failed = []

    n_src = len(args.sources)
    for idx, s in enumerate(args.sources, 1):
        cfg = SOURCES[s]
        kind = cfg["kind"]
        print(f"\n==================== [{idx}/{n_src}] {s} ({cfg['lang']}, {kind}) ====================", flush=True)
        n_before = len(all_results)
        try:
            if kind == "hf_parquet":
                all_results += run_hf_parquet_source(s, cfg, args, done)
            elif kind == "hf_tar":
                all_results += run_hf_tar_source(s, cfg, args, done)
            elif kind == "external_ssc":
                all_results += run_external_ssc(s, cfg, args, done)
            elif kind == "external_fi_parl_eval":
                all_results += run_external_fi_parl_eval(s, cfg, args, done)
            elif kind == "external_local":
                all_results += run_external_local(s, cfg, args, done)
        except Exception as e:
            print(f"[error] !! {s} failed: {type(e).__name__}: {str(e)[:400]}", flush=True)
            failed.append(s)
            continue
        new = all_results[n_before:]
        for split in sorted({x["split"] for x in new}):
            if not any(x.get("out", 0) for x in new if x["split"] == split):
                print(f"[error] !! {s}/{split}: every utterance was dropped", flush=True)
                failed.append(f"{s}/{split}")

    # Rebuild manifest from the authoritative done_shards ledger
    manifest: dict = {}
    for rec in done.values():
        m = manifest.setdefault(rec["split"], {}).setdefault(rec["source"], Counter())
        for k, v in rec.items():
            if isinstance(v, (int, float)):
                m[k] += v
    manifest_json = {sp: {src: dict(c) for src, c in d.items()} for sp, d in manifest.items()}
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest_json, f, indent=1)

    print("\nsplit        source              lang     hours     utts   dropped(text/dur/dec/qual)")
    for split, d in sorted(manifest_json.items()):
        by_lang = Counter()
        for src, v in sorted(d.items()):
            lang = SOURCES.get(src, {}).get("lang", "?")
            by_lang[lang] += v.get("hours", 0.0)
            print(
                f"{split:12s} {src:19s} {lang:4s} {v.get('hours', 0.0):8.1f} {int(v.get('out', 0)):8d}   "
                f"{int(v.get('skip_text', 0))}/{int(v.get('skip_duration', 0))}/"
                f"{int(v.get('skip_decode', 0))}/{int(v.get('skip_quality', 0))}"
            )
        lang_str = "  ".join(f"{k}:{h:.1f}h" for k, h in sorted(by_lang.items()))
        print(f"{split:12s} {'TOTAL':19s}      {sum(v.get('hours', 0.0) for v in d.values()):8.1f}   ({lang_str})")

    # Also upload manifest.json & transcripts if uploading to HF / Berzelius
    if args.upload_repo:
        from huggingface_hub import HfApi
        api = HfApi()
        api.upload_file(path_or_fileobj=manifest_path, path_in_repo="manifest.json", repo_id=args.upload_repo, repo_type="dataset")
        done_path = os.path.join(args.out_dir, "done_shards.json")
        if os.path.exists(done_path):
            api.upload_file(path_or_fileobj=done_path, path_in_repo="done_shards.json", repo_id=args.upload_repo, repo_type="dataset")
        tdir = os.path.join(args.out_dir, "transcripts")
        if os.path.isdir(tdir):
            api.upload_folder(folder_path=tdir, path_in_repo="transcripts", repo_id=args.upload_repo, repo_type="dataset")
    if args.rsync_dest:
        for fn in ("manifest.json", "done_shards.json"):
            p = os.path.join(args.out_dir, fn)
            if os.path.exists(p):
                subprocess.run(["rsync", "-av", "--mkpath", p, f"{args.rsync_dest.rstrip('/')}/"], check=True)
        tdir = os.path.join(args.out_dir, "transcripts")
        if os.path.isdir(tdir):
            subprocess.run(["rsync", "-av", "--mkpath", tdir + "/", f"{args.rsync_dest.rstrip('/')}/transcripts/"], check=True)

    if failed:
        sys.exit(f"[error] !! incomplete sources: {', '.join(failed)} (fix and re-run; finished shards are skipped)")


if __name__ == "__main__":
    main()
