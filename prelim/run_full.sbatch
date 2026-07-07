#!/bin/bash
#SBATCH -J ccjepa-prelim
#SBATCH -p gpu                 # Bouchet GPU partition (rtx_5000_ada:4 per node)
#SBATCH -A pi_ref4
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o prelim/results/full_%j.out
#SBATCH -e prelim/results/full_%j.out

# Full E1-E5 battery on a GPU node. Submit with:  sbatch prelim/run_full.sbatch

set -euo pipefail
cd /nfs/roberts/project/pi_ref4/$USER/ntp

PY=.venv/bin/python
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false
# GPU compute nodes have no internet (the working proxy is this login node's
# localhost tunnel), so run fully offline from a shared-FS cache pre-staged on
# the login node.
export HF_HOME=/nfs/roberts/project/pi_ref4/$USER/ntp/.hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "host=$(hostname)  job=${SLURM_JOB_ID:-NA}"
nvidia-smi -L || echo "WARNING: no GPU visible"
$PY -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.device_count())"

# Full data, all experiments, full WinoBias test split, full erasure sweep.
$PY -m prelim.run_prelim \
    --model Qwen/Qwen3-0.6B \
    --experiments e1,e2,e3,e4,e5 \
    --winobias-split test \
    --alphas 0,0.1,0.25,0.5,0.75,1.0 \
    --n-splits 5 \
    --out prelim/results/qwen3_full_${SLURM_JOB_ID:-local}.json

# Gated model (needs `huggingface-cli login` first):
# $PY -m prelim.run_prelim --model meta-llama/Llama-3.2-1B-Instruct \
#     --winobias-split test --out prelim/results/llama32_1b_full.json
