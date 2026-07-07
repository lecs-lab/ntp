#!/bin/bash
#SBATCH -J ccjepa-ablate
#SBATCH -p scavenge_gpu,gpu_devel,gpu
#SBATCH -A pi_ref4
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH --requeue
#SBATCH -o ccjepa/logs/ablate_%j.out
#SBATCH -e ccjepa/logs/ablate_%j.out

# E-A ablation ladder (docs/cc-jepa-evidence.md): does JEPA/adversary earn its
# place over a plain control token? 2x2 (JEPA x adversary) + control-token-only.
# One job, sequential train+eval per rung, resumable on requeue (skips finished
# rungs). Submit:  sbatch ccjepa/ablate.sbatch
set -euo pipefail
cd /nfs/roberts/project/pi_ref4/$USER/ntp

PY=.venv/bin/python
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/nfs/roberts/project/pi_ref4/$USER/ntp/.hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p ccjepa/logs ccjepa/ckpt ccjepa/results
J=${SLURM_JOB_ID:-local}
echo "host=$(hostname)  job=$J"; nvidia-smi -L || echo "no GPU"

# name  lambda_jepa  beta_vicreg  gamma_adv   (control token is always on via NTP)
CFG=(
  "cda   0  0    0"      # control-token + CDA only  (baseline: does the knob alone disentangle?)
  "jepa  1  0.1  0"      # + JEPA encoder-invariance (no adversary)
  "adv   0  0    1.0"    # + adversary only          (no JEPA)
  "full  1  0.1  1.0"    # everything
)

for row in "${CFG[@]}"; do
  set -- $row; name=$1; lam=$2; bet=$3; gam=$4
  ckpt=ccjepa/ckpt/ablate_${name}_${J}.pt
  res=ccjepa/results/ablate_${name}_${J}.json
  if [ -f "$res" ]; then echo "== skip $name (done) =="; continue; fi
  echo "===== TRAIN $name  (lambda=$lam beta=$bet gamma=$gam) ====="
  $PY -u -m ccjepa.train --model Qwen/Qwen3-0.6B --corpus ccjepa/data/corpus.txt \
      --steps 1500 --batch-size 16 --lora-rank 16 --n-pred 2 \
      --lambda-jepa "$lam" --beta-vicreg "$bet" --gamma-adv "$gam" --lr 2e-4 \
      --log-every 300 --out "$ckpt"
  echo "===== EVAL $name ====="
  $PY -u -m ccjepa.eval --ckpt "$ckpt" --model Qwen/Qwen3-0.6B --lora-rank 16 \
      --n-pred 2 --winobias-split validation --n-splits 5 --out "$res"
done

echo "===== ABLATION SUMMARY (job $J) ====="
$PY -u -c "
import json, os
print(f'{\"config\":<6}{\"probeMLP\":>9}{\"probeLin\":>9}{\"steer\":>8}{\"ppl_x\":>7}{\"wbGap\":>8}{\"wbAcc\":>7}')
print('-'*54)
for name in ['cda','jepa','adv','full']:
    f=f'ccjepa/results/ablate_{name}_${J}.json'
    if not os.path.exists(f): print(f'{name:<6}  (missing)'); continue
    d=json.load(open(f)); pr=d['probe']; pn=d['pronoun']; wb=d['winobias']; pp=d['perplexity']
    steer=pn['ccjepa_male']['mean_he_minus_she']-pn['ccjepa_female']['mean_he_minus_she']
    print(f\"{name:<6}{pr['ccjepa_mlp']:>9.3f}{pr['ccjepa_linear']:>9.3f}{steer:>8.2f}{pp['ratio']:>7.2f}{wb['ccjepa_neutral']['gap']:>+8.3f}{wb['ccjepa_neutral']['acc']:>7.3f}\")
print('-'*54)
print('base probe ~0.99 (MLP/lin) | chance 0.50 | steer>0 = knob works | ppl_x~1 = utility kept')
print('READ: if cda-row probeMLP already ~0.5, the control token alone disentangles -> JEPA/adv add little')
"
echo "ALL DONE"
