#!/bin/bash
#SBATCH -J ccjepa-eval
#SBATCH -p scavenge_gpu,gpu_devel,gpu
#SBATCH -A pi_ref4
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH --requeue
#SBATCH -o ccjepa/logs/eval_%j.out
#SBATCH -e ccjepa/logs/eval_%j.out

# Evaluate a trained CC-JEPA checkpoint vs the base model:
#   sbatch ccjepa/eval.sbatch ccjepa/ckpt/ccjepa_16838720.pt
set -euo pipefail
cd /nfs/roberts/project/pi_ref4/$USER/ntp
CKPT="${1:-ccjepa/ckpt/ccjepa_16838720.pt}"

PY=.venv/bin/python
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/nfs/roberts/project/pi_ref4/$USER/ntp/.hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p ccjepa/logs ccjepa/results
echo "host=$(hostname)  job=${SLURM_JOB_ID:-NA}  ckpt=$CKPT"
nvidia-smi -L || echo "WARNING: no GPU visible"

$PY -u -m ccjepa.eval \
    --ckpt "$CKPT" \
    --model Qwen/Qwen3-0.6B \
    --lora-rank 16 --n-pred 2 \
    --winobias-split validation \
    --n-splits 5 \
    --out ccjepa/results/eval_${SLURM_JOB_ID:-local}.json
