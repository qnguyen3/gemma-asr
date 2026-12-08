#!/usr/bin/env bash
# Bootstrap a fresh Hetzner Cloud CCX63 (Ubuntu 24.04, 48 vCPU, 192 GB RAM, 960 GB NVMe, 10 Gbps Helsinki)
# for Tier 2 Nordic + English ASR data preparation.
#
# Usage:
#   bash scripts/setup_ccx63.sh
set -euo pipefail

sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    python3-venv python3-pip git tmux rsync aria2 ffmpeg libsndfile1 curl ca-certificates

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Data prep does not need CUDA torch; install CPU-only torch wheel (~200 MB instead of 3 GB)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

echo ""
echo "Setup complete. Next steps:"
echo "  1. source .venv/bin/activate"
echo "  2. hf auth login   # needed for gated auto-approve repos (gigaspeech, spgispeech, coral-v3) + upload"
echo "  3. Accept 1-click terms on HF for:"
echo "       - https://huggingface.co/datasets/speechcolab/gigaspeech"
echo "       - https://huggingface.co/datasets/kensho/spgispeech"
echo "       - https://huggingface.co/datasets/CoRal-project/coral-v3"
echo "  4. Run inside tmux:"
echo "       python scripts/prepare_data.py --out_dir data/prepared --raw_dir data/raw \\"
echo "           --workers 48 --download_workers 24 --batch_files 48 --delete_raw \\"
echo "           --upload_repo <your-org>/<your-private-repo> --allow_restricted_upload --delete_prepared"
echo "  5. Build vocab & upload units.json:"
echo "       python scripts/build_vocab.py --data_dir data/prepared --max_vocab 32000"
