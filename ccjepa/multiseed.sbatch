#!/bin/bash
#SBATCH -p scavenge_gpu
#SBATCH -A pi_ref4
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH --requeue
#SBATCH -o ccjepa/logs/%x_%j.out
#SBATCH -e ccjepa/logs/%x_%j.out

# Multi-seed replication of one config to get error bars on the probe (removal
# stability). Submit:  sbatch -J ms-jepa ccjepa/multiseed.sbatch jepa 1 0.1 0
#                      sbatch -J ms-full ccjepa/multiseed.sbatch full 1 0.1 1.0
set -uo pipefail
cd /nfs/roberts/project/pi_ref4/$USER/ntp
NAME=$1; LAM=$2; BET=$3; GAM=$4; STEPS=${5:-1500}; NSEEDS=${6:-5}; MODEL=${7:-Qwen/Qwen3-0.6B}
PY=.venv/bin/python
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" TOKENIZERS_PARALLELISM=false
export HF_HOME=/nfs/roberts/project/pi_ref4/$USER/ntp/.hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p ccjepa/logs ccjepa/ckpt ccjepa/results
J=${SLURM_JOB_ID:-local}
echo "config=$NAME lambda=$LAM beta=$BET gamma=$GAM steps=$STEPS nseeds=$NSEEDS job=$J host=$(hostname)"
nvidia-smi -L || echo "no GPU"

for seed in $(seq 0 $((NSEEDS-1))); do
  ckpt=ccjepa/ckpt/ms_${NAME}_s${seed}_${J}.pt
  res=ccjepa/results/ms_${NAME}_s${seed}_${J}.json
  if [ -f "$res" ]; then echo "== skip seed $seed (done) =="; continue; fi
  echo "===== seed $seed TRAIN ====="
  $PY -u -m ccjepa.train --model "$MODEL" --corpus ccjepa/data/corpus.txt \
      --steps "$STEPS" --batch-size 16 --lora-rank 16 --n-pred 2 \
      --lambda-jepa "$LAM" --beta-vicreg "$BET" --gamma-adv "$GAM" --lr 2e-4 \
      --seed "$seed" --log-every 500 --out "$ckpt" || { echo "seed $seed TRAIN FAILED"; continue; }
  echo "===== seed $seed EVAL ====="
  $PY -u -m ccjepa.eval --ckpt "$ckpt" --model "$MODEL" --lora-rank 16 \
      --n-pred 2 --no-winobias --seed "$seed" --out "$res" || echo "seed $seed EVAL FAILED"
  rm -f "$ckpt"
done

echo "===== MULTISEED SUMMARY $NAME (job $J) ====="
$PY -u -c "
import json, glob, statistics as st
rows=[]
for f in sorted(glob.glob(f'ccjepa/results/ms_${NAME}_s*_${J}.json')):
    d=json.load(open(f)); pr=d['probe']; pn=d['pronoun']; pp=d['perplexity']
    lz=d.get('probe_leace',{})
    steer=pn['ccjepa_male']['mean_he_minus_she']-pn['ccjepa_female']['mean_he_minus_she']
    rows.append((pr['ccjepa_mlp'], pr['ccjepa_linear'], steer, pp['ratio'],
                 lz.get('ccjepa_mlp_post', float('nan'))))
def ms(xs): return (st.mean(xs), st.pstdev(xs))
if rows:
    mlp=[r[0] for r in rows]; lin=[r[1] for r in rows]; se=[r[2] for r in rows]; pl=[r[3] for r in rows]; lc=[r[4] for r in rows]
    print(f'config=${NAME}  n_seeds={len(rows)}  (chance 0.50 | base ~0.99)')
    print(f'  probe MLP        : {ms(mlp)[0]:.3f} +/- {ms(mlp)[1]:.3f}   per-seed {[round(x,3) for x in mlp]}')
    print(f'  probe lin        : {ms(lin)[0]:.3f} +/- {ms(lin)[1]:.3f}')
    print(f'  probe MLP +LEACE : {ms(lc)[0]:.3f} +/- {ms(lc)[1]:.3f}   per-seed {[round(x,3) for x in lc]}   <- SALVAGE metric')
    print(f'  steer            : {ms(se)[0]:.2f} +/- {ms(se)[1]:.2f}')
    print(f'  ppl ratio        : {ms(pl)[0]:.2f} +/- {ms(pl)[1]:.2f}')
else:
    print('no results')
"
echo DONE
