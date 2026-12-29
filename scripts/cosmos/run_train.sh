# Used by the train_*.sbatch files: starts or continues the training in $OUT_DIR. Not meant to be run directly.
set -euo pipefail
source "${REPO_DIR:-${PROJ_ROOT:?export PROJ_ROOT before sbatch}/repo}/scripts/cosmos/common.sh"
activate_env
check_node
OUT_DIR="${OUT_DIR:-${PROJ_ROOT}/runs/nordic_en}"
mkdir -p "${OUT_DIR}"

# train.py saves and stops 15 minutes before this time.
END="${SLURM_JOB_END_TIME:-$(date -d "$(squeue -h -j "${SLURM_JOB_ID}" -o %e)" +%s)}"
ARGS=(--data_dir "${DATA_DIR}" --out_dir "${OUT_DIR}" --source_weights "${SOURCE_WEIGHTS}" --deadline "${END}"
      --d_model 768 --n_layers 8 --n_heads 12 --unfreeze_top_k 2 --lr 8e-4 --encoder_lr 5e-5
      --max_batch_seconds "${BATCH_SECONDS}" --accum_steps "${ACCUM_STEPS}"
      --max_steps "${MAX_STEPS:-40000}" --warmup_steps 2000 --eval_every 2000 --save_every 1000 --save_minutes 30
      --num_workers "${NUM_WORKERS}" $(wandb_args) ${EXTRA_ARGS:-})
# Optional: keep streamed data on the node's own disk, so later passes in the same job are read locally.
# (Not NODE_TMP: a job can inherit the login node's relative value "snic_tmp", which would fill the home folder.)
if [ "${LOCAL_CACHE:-1}" = 1 ] && [[ "${SNIC_TMP:-}" = /* ]]; then ARGS+=(--cache_dir "${SNIC_TMP}/shards"); fi

if [ -n "${PUSH_REPO}" ]; then ARGS+=(--push_repo "${PUSH_REPO}"); fi

echo "[train] ${SLURM_NTASKS:-1} GPU(s), out_dir ${OUT_DIR}, ends $(date -d "@${END}")"
rc=0
if [ "${SLURM_NTASKS:-1}" -gt 1 ]; then  # one task per GPU (not torchrun: it hides the exit code)
    export MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)" MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
    srun --cpus-per-task="${SLURM_CPUS_PER_TASK}" bash -c 'export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS LOCAL_RANK=$SLURM_LOCALID
        exec python scripts/train.py "$@"' _ "${ARGS[@]}" || rc=$?
else
    python scripts/train.py "${ARGS[@]}" || rc=$?
fi

if [ "$rc" = 75 ]; then
    echo "[train] time limit reached before max_steps; submit the same job again to continue"
    exit 0
fi
exit "$rc"
