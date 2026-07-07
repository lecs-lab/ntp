#!/bin/bash
#SBATCH -J ccjepa-diag
#SBATCH -p scavenge_gpu
#SBATCH -A pi_ref4
#SBATCH --gpus=1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH --requeue
#SBATCH -o ccjepa/logs/diag_%j.out
#SBATCH -e ccjepa/logs/diag_%j.out

# D diagnostic: calibrate ONLY c_neutral with the symmetry loss.
set -euo pipefail
cd /nfs/roberts/project/pi_ref4/$USER/ntp
export HF_HOME=/nfs/roberts/project/pi_ref4/$USER/ntp/.hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi -L || echo "no GPU"
CKPT="${1:-ccjepa/ckpt/ccjepa_17026699.pt}"
OUT="${2:-${CKPT%.pt}_calib.pt}"
.venv/bin/python -u -m ccjepa.diag_neutral \
    --ckpt "$CKPT" --steps 400 --out "$OUT"
