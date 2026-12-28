#!/bin/bash
# Full training on the A100 80 GB nodes (one GPU per node, whole node reserved):
#
#   export PROJ_ROOT=/lunarc/nobackup/projects/<project>/gemma-asr
#   sbatch [-A <project>] [--nodes=2] scripts/cosmos/train_a100.sbatch
#
# Submit the same command again to continue a stopped run. To stop early without losing work: touch $OUT_DIR/STOP
#SBATCH -J gemma-asr
#SBATCH -p gpua100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH -t 168:00:00
#SBATCH -o gemma-asr-%j.out
#SBATCH -e gemma-asr-%j.out

# Audio per optimizer step stays about 9,600 s, which the learning rate was chosen for, whatever the number of nodes.
export BATCH_SECONDS="${BATCH_SECONDS:-1600}"
TOTAL=9600
export ACCUM_STEPS="${ACCUM_STEPS:-$(( (TOTAL + BATCH_SECONDS * SLURM_NTASKS / 2) / (BATCH_SECONDS * SLURM_NTASKS) ))}"
[ "${ACCUM_STEPS}" -ge 1 ] || export ACCUM_STEPS=1
export NUM_WORKERS="${NUM_WORKERS:-16}"
source "${REPO_DIR:-${PROJ_ROOT:?export PROJ_ROOT before sbatch}/repo}/scripts/cosmos/run_train.sh"
