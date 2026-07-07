#!/bin/bash
#SBATCH -J ccjepa-l24
#SBATCH -p scavenge_gpu,gpu_devel,gpu   # scavenge first = fastest start (preemptible)
#SBATCH -A pi_ref4
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH --requeue                        # auto-requeue if a scavenge node is reclaimed
#SBATCH -o prelim/results/latelayer_%j.out
#SBATCH -e prelim/results/latelayer_%j.out

# E2/E4/E5 at a LATE layer (24) — where the CC-JEPA design actually operates —
# to check whether the near-linear cheat (E2), linear-erasure insufficiency (E4),
# and especially the intrinsic->extrinsic non-transfer (E5) still hold there.

set -euo pipefail
cd /nfs/roberts/project/pi_ref4/$USER/ntp

PY=.venv/bin/python
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/nfs/roberts/project/pi_ref4/$USER/ntp/.hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "host=$(hostname)  job=${SLURM_JOB_ID:-NA}"
nvidia-smi -L || echo "WARNING: no GPU visible"

$PY -m prelim.run_prelim \
    --model Qwen/Qwen3-0.6B \
    --experiments e2,e4,e5 \
    --layer 24 \
    --alphas 0,0.1,0.25,0.5,0.75,1.0 \
    --n-splits 5 \
    --out prelim/results/qwen3_layer24_${SLURM_JOB_ID:-local}.json
