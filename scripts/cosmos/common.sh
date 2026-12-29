# Shared settings for the COSMOS scripts. Sourced, not run. Every value can be overridden from the environment.
export PROJ_ROOT="${PROJ_ROOT:?set PROJ_ROOT to a folder in your project storage, e.g. /lunarc/nobackup/projects/<project>/gemma-asr}"
export REPO_DIR="${REPO_DIR:-${PROJ_ROOT}/repo}"
export ENV_DIR="${ENV_DIR:-${PROJ_ROOT}/env}"
export DATA_DIR="${DATA_DIR:-hf://datasets/qnguyen3/nordic-en-asr-prepared}"
export WANDB_PROJECT_NAME="${WANDB_PROJECT_NAME:-gemma-asr-nordic}"
# The full training overwrites best.pt in this model repo with each new best; PUSH_REPO= turns that off.
export PUSH_REPO="${PUSH_REPO-qnguyen3/gemma-asr-nordic}"
export SOURCE_WEIGHTS="${SOURCE_WEIGHTS:-${REPO_DIR}/configs/source_weights.json}"

export HF_HOME="${HF_HOME:-${PROJ_ROOT}/hf_cache}"
# Project storage is shared with your group: keep the Hugging Face token in your own home folder.
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HOME}/.cache/huggingface/token}"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTORCH_ALLOC_CONF=expandable_segments:True

activate_env() {
    [ -x "${ENV_DIR}/bin/python" ] || { echo "No Python environment in ${ENV_DIR}; run scripts/cosmos/setup.sh first"; exit 1; }
    export PATH="${ENV_DIR}/bin:${PATH}"
    cd "${REPO_DIR}"
}

check_node() {
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || { echo "[error] no GPU on this node"; exit 1; }
    python - <<'PY'
import sys, requests, torch
if not torch.cuda.is_available():
    sys.exit("[error] PyTorch cannot use the GPU. Reinstall it for this driver, see TORCH_INDEX in scripts/cosmos/setup.sh")
print(f"[ok] torch {torch.__version__} on {torch.cuda.get_device_name(0)}, bf16 {torch.cuda.is_bf16_supported()}")
for url, need in (("https://huggingface.co", True), ("https://api.wandb.ai", False)):
    try:
        requests.get(url, timeout=20)
        print("[ok] reached", url)
    except requests.RequestException as e:
        print("[error]" if need else "[warning]", "cannot reach", url, type(e).__name__)
        if need:
            sys.exit("This node has no internet access, so the data cannot be streamed.")
from huggingface_hub import HfApi
import os
repo = os.environ["DATA_DIR"]
if repo.startswith("hf://"):
    HfApi().dataset_info(repo.removeprefix("hf://datasets/").split("@")[0])
    print("[ok] can read", repo)
PY
}

wandb_args() {  # logging is skipped, not fatal, when you are not logged in
    if [ -n "${WANDB_API_KEY:-}" ] || grep -qsE 'api\.wandb\.ai|api\.forge\.coreweave\.com' "${HOME}/.netrc"; then
        echo "--wandb ${WANDB_PROJECT_NAME}"
    else
        echo "[warning] not logged in to wandb (run: wandb login); metrics go to metrics.jsonl only" >&2
    fi
}
export TQDM_MININTERVAL="${TQDM_MININTERVAL:-30}"  # keep progress bars from flooding the job log
