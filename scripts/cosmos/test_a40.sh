#!/bin/bash
# Short test (roughly 20-30 minutes) of everything the real run needs: GPU, internet, batch size, streaming, saving,
# resuming, evaluation and wandb.
#
# On an A40: LUNARC allows only interactive use of the gpua40 partition (batch jobs there may be killed). Open the
# LUNARC HPC Desktop, start a terminal on an A40 node, and run:
#
#   export PROJ_ROOT=/lunarc/nobackup/projects/<project>/gemma-asr
#   bash scripts/cosmos/test_a40.sh
#
# On an A100, as a normal job (the #SBATCH lines below select the 40 GB nodes):
#
#   sbatch [-A <project>] scripts/cosmos/test_a40.sh
#   sbatch [-A <project>] -p gpua100 --gres=none --cpus-per-task=48 scripts/cosmos/test_a40.sh      # 80 GB nodes
#SBATCH -J gemma-asr-test
#SBATCH -p gpua100i
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH -t 01:00:00
#SBATCH -o gemma-asr-test-%j.out
#SBATCH -e gemma-asr-test-%j.out
set -euo pipefail
source "${REPO_DIR:-${PROJ_ROOT:?export PROJ_ROOT first}/repo}/scripts/cosmos/common.sh"
activate_env
echo "== 1/4 node"
check_node
RUN="${PROJ_ROOT}/runs/test_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${RUN}"

echo "== 2/4 largest batch"
python scripts/find_batch.py --units "${DATA_DIR}/units.json" --out "${RUN}/batch.txt"
BATCH="$(cat "${RUN}/batch.txt")"

CPUS="$(env -u OMP_NUM_THREADS nproc)"  # plain nproc reports OMP_NUM_THREADS, which common.sh sets to 2
WORKERS="${NUM_WORKERS:-$(( CPUS > 10 ? 8 : (CPUS > 3 ? CPUS - 2 : 1) ))}"
train() {
    python scripts/train.py --data_dir "${DATA_DIR}" --out_dir "${RUN}" --source_weights "${SOURCE_WEIGHTS}" \
        --d_model 768 --n_layers 8 --n_heads 12 --unfreeze_top_k 2 --max_batch_seconds "${BATCH}" --accum_steps 2 \
        --num_workers "${WORKERS}" --buffer_utts 1500 --log_every 10 --warmup_steps 100 \
        --eval_sources sv_fleurs en_fleurs da_fleurs no_fleurs fi_fleurs --max_eval_utts 50 $(wandb_args) "$@"
}
echo "== 3/4 train 100 steps on streamed data (batch ${BATCH} s, ${WORKERS} workers), then evaluate and save"
train --max_steps 100 --eval_every 100
echo "== 4/4 start again: must continue at step 100"
train --max_steps 150 --eval_every 1000 2>&1 | tee "${RUN}/resume.log"
grep -q "resumed at step 100" "${RUN}/resume.log" || { echo "[error] the run did not resume"; exit 1; }

python - "${RUN}" "${BATCH}" <<'PY'
import json, statistics, sys
run, batch = sys.argv[1], sys.argv[2]
rec = [r for r in map(json.loads, open(f"{run}/metrics.jsonl")) if "loss" in r and 20 < r["step"] != 110]
speed, wait = (statistics.median(r[k] for r in rec) for k in ("rtf_x", "data_wait"))
print(f"\n== TEST PASSED ==\nbatch that fits:      --max_batch_seconds {batch}")
print(f"loss:                 {rec[0]['loss']:.2f} -> {rec[-1]['loss']:.2f}")
print(f"speed:                {speed:.0f} hours of audio per hour on this GPU")
print(f"waiting for data:     {wait:.0%} of the time" + ("  <- streaming is too slow, use more workers" if wait > 0.15 else ""))
print(f"40,000 steps would take about {40000 * 9600 / 3600 / speed / 24:.1f} days on one GPU like this one")
print(f"files:                {run} (can be deleted)")
PY
