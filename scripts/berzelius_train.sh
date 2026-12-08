#!/usr/bin/env bash
#SBATCH --job-name=gemma-asr-nordic-en
#SBATCH --account=berzelius-2026-XXX          # <-- replace with your NAISS/Berzelius project ID
#SBATCH --partition=berzelius-hopper          # H200 partition (change if your allocation uses default)
#SBATCH --gpus=4                              # 4x NVIDIA H200 (141 GB VRAM, 56 Xeon cores, 1 TB RAM)
#SBATCH --time=16:00:00                       # 40k steps ~9-12h; 60k steps ~14-18h
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# =============================================================================
# Berzelius 4xH200 Training Script (Nordic + English CTC on EmbeddingGemma 2)
#
# BEFORE SUBMITTING (run once on the Berzelius LOGIN node, which has internet):
#   1. Download prepared shards into $PROJ_DATA (via hf download or rsync from CCX63)
#   2. Pre-cache google/embeddinggemma-2 weights into $HF_HOME:
#        HF_HOME=/proj/<proj>/hf_cache python -c \
#          "from transformers import AutoModel, AutoTokenizer, AutoFeatureExtractor; \
#           m='google/embeddinggemma-2'; AutoTokenizer.from_pretrained(m); \
#           AutoFeatureExtractor.from_pretrained(m); AutoModel.from_pretrained(m, vision_config=None)"
# =============================================================================
set -euo pipefail

PROJ_ROOT="${PROJ_ROOT:-/proj/your_project/gemma-asr}"
PROJ_DATA="${PROJ_DATA:-${PROJ_ROOT}/data/prepared}"
OUT_DIR="${OUT_DIR:-${PROJ_ROOT}/runs/nordic_en_t2}"
export HF_HOME="${HF_HOME:-${PROJ_ROOT}/hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4

mkdir -p logs "${OUT_DIR}"
source "${PROJ_ROOT}/.venv/bin/activate"

# Optional: stage prepared data onto node-local NVMe (/scratch/local, 30 TB) for zero Lustre latency.
# Set STAGE_LOCAL=0 to read directly from $PROJ_DATA (Berzelius VAST storage is also very fast).
STAGE_LOCAL="${STAGE_LOCAL:-1}"
if [ "${STAGE_LOCAL}" = "1" ] && [ -d "/scratch/local" ]; then
    LOCAL_DATA="/scratch/local/${SLURM_JOB_ID}_prepared"
    echo "[stage] copying ${PROJ_DATA} -> ${LOCAL_DATA}"
    mkdir -p "${LOCAL_DATA}"
    rsync -a "${PROJ_DATA}/" "${LOCAL_DATA}/"
    DATA_DIR="${LOCAL_DATA}"
else
    DATA_DIR="${PROJ_DATA}"
fi

# Upsample non-parliamentary / dialect / conversational sources so formal parliamentary audio
# does not dominate training, while keeping Swedish + English as the primary share.
SOURCE_WEIGHTS='{
  "sv_nst": 4.0,
  "sv_cv17": 6.0,
  "sv_fleurs": 4.0,
  "sv_yodas_granary": 3.0,
  "en_ami": 4.0,
  "en_voxpopuli": 2.0,
  "en_cv17": 2.0,
  "en_fleurs": 4.0,
  "da_coral3": 2.5,
  "da_cv17": 6.0,
  "da_fleurs": 4.0,
  "no_nst": 2.0,
  "no_npsc": 3.0,
  "no_samtale": 8.0,
  "no_fleurs": 4.0,
  "fi_lahjoita": 2.0,
  "fi_yodas_granary": 2.0,
  "fi_cv17": 6.0,
  "fi_fleurs": 4.0
}'

torchrun --nproc_per_node 4 "${PROJ_ROOT}/scripts/train.py" \
    --data_dir "${DATA_DIR}" \
    --out_dir "${OUT_DIR}" \
    --d_model 768 \
    --n_layers 8 \
    --n_heads 12 \
    --unfreeze_top_k 2 \
    --lr 8e-4 \
    --encoder_lr 5e-5 \
    --max_batch_seconds 2400 \
    --max_steps 40000 \
    --warmup_steps 2000 \
    --num_workers 12 \
    --eval_every 2000 \
    --save_every 2000 \
    --source_weights "${SOURCE_WEIGHTS}"
