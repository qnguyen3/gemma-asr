#!/usr/bin/env bash
# One-time setup, on a COSMOS login node:   PROJ_ROOT=/lunarc/nobackup/projects/<project>/gemma-asr bash scripts/cosmos/setup.sh
#
# If the GPU driver is too old for the default PyTorch build, rerun with an older CUDA build, for example:
#   TORCH_INDEX=https://download.pytorch.org/whl/cu126 PROJ_ROOT=... bash scripts/cosmos/setup.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_DIR="${REPO_DIR:-$(cd "${HERE}/../.." && pwd)}"
source "${HERE}/common.sh"
mkdir -p "${PROJ_ROOT}/runs" "${PROJ_ROOT}/logs" "${HF_HOME}"

if [ ! -x "${ENV_DIR}/bin/python" ]; then
    module load "${CONDA_MODULE:-Anaconda3}"
    conda create -y -p "${ENV_DIR}" --override-channels -c conda-forge python=3.12 pip
fi
export PATH="${ENV_DIR}/bin:${PATH}" PYTHONNOUSERSITE=1
if [ -n "${TORCH_INDEX:-}" ]; then
    python -m pip install --force-reinstall torch --index-url "${TORCH_INDEX}"
fi
python -m pip install -r "${REPO_DIR}/requirements.txt"

[ -s "${HF_TOKEN_PATH}" ] || [ -n "${HF_TOKEN:-}" ] || { echo; echo "Log in to Hugging Face with a token that can read the dataset:"; hf auth login; }
echo "[setup] downloading the encoder and vocabulary"
cd "${REPO_DIR}"
python - <<'PY'
import os, sys
sys.path.insert(0, ".")
from gemma_asr import hub
from gemma_asr.model import load_gemma_parts
from gemma_asr.features import LogMel
from gemma_asr.units import Units
d = os.environ["DATA_DIR"]
u = Units.load(hub.download(d + "/units.json") if hub.is_remote(d) else d + "/units.json")
load_gemma_parts(u.model_id, u.gemma_ids[:1]); LogMel(u.model_id)
print("[setup] ok,", len(u), "units")
PY
echo
echo "Setup finished. For live metrics also run:  ${ENV_DIR}/bin/wandb login"
