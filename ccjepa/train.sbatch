#!/bin/bash
#SBATCH -J ccjepa-train
#SBATCH -p scavenge_gpu,gpu_devel,gpu   # scavenge first = fastest start (preemptible)
#SBATCH -A pi_ref4
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:30:00
#SBATCH --requeue                        # auto-requeue if a scavenge node is reclaimed
#SBATCH -o ccjepa/logs/train_%j.out
#SBATCH -e ccjepa/logs/train_%j.out

# A real CC-JEPA training run on GPU. Submit:  sbatch ccjepa/train.sbatch
# NOTE: trains on the template-generated counterfactual corpus (data.build_corpus);
# swapping in a real corpus is the next substantive step (see ccjepa/README.md).

set -euo pipefail
cd /nfs/roberts/project/pi_ref4/$USER/ntp

PY=.venv/bin/python
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/nfs/roberts/project/pi_ref4/$USER/ntp/.hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p ccjepa/logs ccjepa/ckpt
echo "host=$(hostname)  job=${SLURM_JOB_ID:-NA}"
nvidia-smi -L || echo "WARNING: no GPU visible"

$PY -u -m ccjepa.train \
    --model Qwen/Qwen3-0.6B \
    --corpus ccjepa/data/corpus.txt \
    --steps 2000 \
    --batch-size 16 \
    --lora-rank 16 \
    --n-pred 2 \
    --lambda-jepa 1.0 \
    --beta-vicreg 0.1 \
    --gamma-adv 1.0 \
    --lr 2e-4 \
    --log-every 100 \
    --out ccjepa/ckpt/ccjepa_${SLURM_JOB_ID:-local}.pt
