# gemma-asr: Multilingual Nordic + English ASR from EmbeddingGemma 2

Turns [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) into a fast non-autoregressive
multilingual CTC ASR model covering **Swedish (`sv`)**, **English (`en`)**, **Danish (`da`)**,
**Norwegian (`no`/`nb`/`nn`)**, and **Finnish (`fi`)** (primary focus: **Swedish + English**).

```
16 kHz wav ─► log-mel (GPU, identical to Gemma4AudioFeatureExtractor)
          ─► EmbeddingGemma 2 audio encoder (USM conformer, 300M, 12 layers, 25 frames/s)
             [bottom 10 layers frozen, top 2 layers unfrozen (~50M trainable)]
          ─► learned softmax mix of its 13 layer outputs
          ─► scaled CTC reader: Linear + depthwise conv + 8 × transformer (d=768, 12 heads, ~59M)
          ─► head over ≤32k units = Gemma tokenizer tokens seen in 5-language training text
             (rows initialised from Gemma's own token embeddings)
          ─► CTC, greedy decoding (~120–125M trainable params total)
```

## Layout

```
gemma_asr/
  text.py      Nordic + English normalization (NFC, lowercase, åäöæø + Latin, apostrophes, tag/digit filter)
  features.py  batched GPU log-mel matching the HF feature extractor
  units.py     CTC unit inventory (subset of Gemma tokens, supports --max_vocab)
  model.py     GemmaCTC: encoder (with --unfreeze_top_k) + reader + head, greedy CTC decoding
  data.py      sharded streaming train loader with duration-bucketed dynamic batches; eval sets
  scoring.py   WER / CER summed across GPUs
scripts/
  setup_ccx63.sh      1-command Ubuntu bootstrap for Hetzner CCX63 data prep
  prepare_data.py     Tier 2 (~35k h) disk-bounded HF + external archive pipeline with HF/rsync streaming
  build_vocab.py      build units.json from prepared Parquet shards OR lightweight transcript logs
  train.py            DDP training with per-language macro-WER tracking
  evaluate.py         per-dataset & per-language WER / CER table
  transcribe.py       transcribe audio files of any length
  berzelius_train.sh  4×H200 Slurm batch script for Berzelius Hopper (offline compute node ready)
```

---

## 1. Tier 2 Data Preparation on Hetzner CCX63 (48 vCPU, 192 GB RAM, 960 GB NVMe, 10 Gbps)

### Setup
```bash
git clone <this-repo> && cd gemma-asr
bash scripts/setup_ccx63.sh
source .venv/bin/activate
hf auth login
```

Accept 1-click auto-approved terms on Hugging Face before starting:
- [speechcolab/gigaspeech](https://huggingface.co/datasets/speechcolab/gigaspeech) (research-only)
- [kensho/spgispeech](https://huggingface.co/datasets/kensho/spgispeech) (research-only)
- [CoRal-project/coral-v3](https://huggingface.co/datasets/CoRal-project/coral-v3) (OpenRAIL-D)

*(Optional Kielipankki corpora for Finnish: download `fi-parliament-asr` and `Lahjoita puhetta` from [kielipankki.fi](https://www.kielipankki.fi/) and unpack into `data/external/fi_parl_kielipankki` and `data/external/fi_lahjoita`.)*

### Default Tier 2 Sources (~35,000 h target, ~2.3 TB prepared FLAC)

| Language | Sources included by default | Tier 2 target |
| :--- | :--- | :--- |
| **Swedish (`sv`)** | `sv_rixvox2` (540 shards ≈ 13k h), `sv_nst` (378 h), `sv_yodas_granary`, `sv_cv17`, `sv_fleurs`, `sv_klang` (eval) | **~14,000 h** |
| **English (`en`)** | `en_loquacious` (1,500 shards ≈ 6k h), `en_gigaspeech` L (2.5k h), `en_spgispeech` (56 shards ≈ 2k h), `en_librispeech` (960 h), `en_voxpopuli` (543 h), `en_ami` (100 h), `en_cv17` (40 shards ≈ 400 h), `en_earnings22` (eval), `en_fleurs` | **~12,000 h** |
| **Danish (`da`)** | `da_unified` (FT Speech + NST + CV + VoxPopuli + CoRal), `da_coral3`, `da_yodas_granary`, `da_cv17`, `da_fleurs`, `da_alvenir_eval` (eval) | **~3,000 h** |
| **Norwegian (`no`)** | `no_ssc` (Stortinget SSC v1.0, 66 GB direct download, capped at 2.4k h), `no_nst` (540 h), `no_npsc` (140 h), `no_samtale` (24 h), `no_fleurs` | **~3,000 h** |
| **Finnish (`fi`)** | `fi_parl_kielipankki` (2.2k h, local Kielipankki), `fi_lahjoita` (1.6k h, local Kielipankki ACA), `fi_yodas_granary`, `fi_eduskunta_hf`, `fi_voxpopuli` (27 h), `fi_cv17`, `fi_fleurs`, `fi_parl_eval` (Zenodo eval) | **~3,000 h** |

Pass `--no_caps` to remove Tier 2 shard/hour caps (full Tier 3 ~65k h scale).

### Smoke Test First (5 languages, ~60 h, no gated repos)
```bash
python scripts/prepare_data.py \
    --sources sv_fleurs en_fleurs da_fleurs no_fleurs fi_fleurs \
    --out_dir data/smoke --raw_dir data/raw --workers 48 --delete_raw
```

### Full Tier 2 Prep (Disk-Bounded for 960 GB NVMe)
`prepare_data.py` downloads at most `--batch_files 48` shards at a time, converts across 48 vCPUs (`--delete_raw`),
streams each batch to your **private** Hugging Face repo (and/or directly via `rsync` to Berzelius `/proj`), and deletes
uploaded local audio shards (`--delete_prepared`) so peak NVMe usage stays under ~300 GB:

```bash
# Option A: Stream to a PRIVATE Hugging Face dataset repo (uses hf_xet)
python scripts/prepare_data.py \
    --out_dir data/prepared --raw_dir data/raw --workers 48 --download_workers 24 \
    --batch_files 48 --delete_raw \
    --upload_repo <your-org>/<your-private-repo> --allow_restricted_upload --delete_prepared

# Option B: Rsync straight to Berzelius /proj (avoids HF private storage quotas, 0 GPU hours used)
python scripts/prepare_data.py \
    --out_dir data/prepared --raw_dir data/raw --workers 48 --download_workers 24 \
    --batch_files 48 --delete_raw \
    --rsync_dest <user>@berzelius.nsc.liu.se:/proj/<project>/gemma-asr/data/prepared --delete_prepared
```

*(Never pass `--allow_restricted_upload` on a public HF repo — it is only for private repos or direct Berzelius rsync.)*

### Build Vocabulary (`units.json`)
Because `prepare_data.py` keeps lightweight gzipped train transcripts under `data/prepared/transcripts/train/*.txt.gz`,
you can build `units.json` right on CCX63 even after `--delete_prepared` removed the audio Parquet files, then upload it:

```bash
python scripts/build_vocab.py --data_dir data/prepared --max_vocab 32000 --min_count 5
hf upload <your-org>/<your-private-repo> data/prepared/units.json units.json --repo-type dataset
```

---

## 2. Training on Berzelius (4 × H200)

Berzelius compute nodes have **no outbound internet access**. On the Berzelius **login node**, run once:
```bash
# 1. Pull prepared dataset into /proj/<project>/gemma-asr/data/prepared
hf download <your-org>/<your-private-repo> --repo-type dataset --local-dir /proj/<project>/gemma-asr/data/prepared

# 2. Pre-cache google/embeddinggemma-2 into $HF_HOME
HF_HOME=/proj/<project>/gemma-asr/hf_cache python -c \
  "from transformers import AutoModel, AutoTokenizer, AutoFeatureExtractor; \
   m='google/embeddinggemma-2'; AutoTokenizer.from_pretrained(m); \
   AutoFeatureExtractor.from_pretrained(m); AutoModel.from_pretrained(m, vision_config=None)"
```

Edit `--account` and `PROJ_ROOT` at the top of [scripts/berzelius_train.sh](scripts/berzelius_train.sh) and submit:
```bash
sbatch scripts/berzelius_train.sh
```

Defaults in `berzelius_train.sh`:
- **Model:** `d_model=768, n_layers=8, n_heads=12, unfreeze_top_k=2` (~120–125M trainable params)
- **Batch:** `max_batch_seconds=2400` per H200 × 4 GPUs = **9,600 s (~2.67 h) per step**
- **Schedule:** `40,000` steps (~95k audio hours seen, **~9–12 h wall-clock / 36–48 GPU-h** on 4×H200)

---

## 3. Evaluate & Transcribe

```bash
torchrun --nproc_per_node 4 scripts/evaluate.py --ckpt runs/nordic_en_t2/best.pt --data_dir data/prepared --split test
python scripts/transcribe.py --ckpt runs/nordic_en_t2/best.pt sample_sv.wav sample_en.mp3
```
