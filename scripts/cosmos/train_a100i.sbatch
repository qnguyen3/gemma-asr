#!/bin/bash
# Full training on the A100 40 GB nodes (1 or 2 GPUs per node, nodes can be shared):
#
#   export PROJ_ROOT=/lunarc/nobackup/projects/<project>/gemma-asr
#   sbatch [-A <project>] [--ntasks-per-node=2 --gres=gpu:2] scripts/cosmos/train_a100i.sbatch
#
# Submit the same command again to continue a stopped run. To stop early without losing work: touch $OUT_DIR/STOP
#SBATCH -J gemma-asr
#SBATCH -p gpua100i
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=11800
#SBATCH -t 168:00:00
#SBATCH -o gemma-asr-%j.out
#SBATCH -e gemma-asr-%j.out

# Audio per optimizer step stays about 9,600 s, which the learning rate was chosen for, whatever the number of GPUs.
export BATCH_SECONDS="${BATCH_SECONDS:-800}"
TOTAL=9600
export ACCUM_STEPS="${ACCUM_STEPS:-$(( (TOTAL + BATCH_SECONDS * SLURM_NTASKS / 2) / (BATCH_SECONDS * SLURM_NTASKS) ))}"
[ "${ACCUM_STEPS}" -ge 1 ] || export ACCUM_STEPS=1
export NUM_WORKERS="${NUM_WORKERS:-12}"
source "${REPO_DIR:-${PROJ_ROOT:?export PROJ_ROOT before sbatch}/repo}/scripts/cosmos/run_train.sh"
