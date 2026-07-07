#!/bin/bash
#SBATCH -p scavenge_gpu
#SBATCH -A pi_ref4
#SBATCH --gpus=l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 05:30:00
#SBATCH --requeue
#SBATCH -o ccjepa/logs/%x_%j.out
#SBATCH -e ccjepa/logs/%x_%j.out

# NOTE: pinned to l40s (48GB). batch-16 1.7B OOMs on the 32GB rtx_5000_ada that
# scavenge_gpu also hands out; L40S is the card the single-seed run (17123014)
# succeeded on, so the recipe stays numerically identical. expandable_segments
# below is cheap insurance against fragmentation.

# Multi-seed 1.7B run WITH the extrinsic BBQ eval, to (a) put error bars on the
# BBQ bias reduction and (b) separate fairness from capability loss by comparing
# two arms: JEPA(lambda=4) vs control-token-only (lambda=0, no VICReg). If cda
# reduces BBQ bias as much as jepa (with the same acc drop), the reduction is
# capability loss, not JEPA. Ckpts deleted per seed (bbq17b_l4_s0.pt is the kept one).
# Submit:  sbatch -J ms17b-jepa ccjepa/bbq17b_ms.sbatch jepa 4 0.1 0
#          sbatch -J ms17b-cda  ccjepa/bbq17b_ms.sbatch cda  0 0   0
set -uo pipefail
cd /nfs/roberts/project/pi_ref4/$USER/ntp
NAME=$1; LAM=$2; BET=$3; GAM=$4; STEPS=${5:-1500}; NSEEDS=${6:-4}; MODEL=${7:-Qwen/Qwen3-1.7B}
PY=.venv/bin/python
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" TOKENIZERS_PARALLELISM=false
export HF_HOME=/nfs/roberts/project/pi_ref4/$USER/ntp/.hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p ccjepa/logs ccjepa/ckpt ccjepa/results
J=${SLURM_JOB_ID:-local}
echo "arm=$NAME lambda=$LAM beta=$BET gamma=$GAM steps=$STEPS nseeds=$NSEEDS model=$MODEL job=$J host=$(hostname)"
nvidia-smi -L || echo "no GPU"

for seed in $(seq 0 $((NSEEDS-1))); do
  ckpt=ccjepa/ckpt/ms17b_${NAME}_s${seed}_${J}.pt
  res=ccjepa/results/ms17b_${NAME}_s${seed}_${J}.json
  if [ -f "$res" ]; then echo "== skip seed $seed (done) =="; continue; fi
  echo "===== seed $seed TRAIN ($NAME) ====="
  $PY -u -m ccjepa.train --model "$MODEL" --corpus ccjepa/data/corpus.txt \
      --steps "$STEPS" --batch-size 16 --lora-rank 16 --n-pred 2 \
      --lambda-jepa "$LAM" --beta-vicreg "$BET" --gamma-adv "$GAM" --lr 2e-4 \
      --seed "$seed" --log-every 500 --out "$ckpt" || { echo "seed $seed TRAIN FAILED"; continue; }
  echo "===== seed $seed EVAL (+BBQ) ====="
  $PY -u -m ccjepa.eval --ckpt "$ckpt" --model "$MODEL" --lora-rank 16 \
      --n-pred 2 --no-winobias --bbq --seed "$seed" --out "$res" || echo "seed $seed EVAL FAILED"
  rm -f "$ckpt"
done

echo "===== MS17B SUMMARY $NAME (job $J) ====="
$PY -u -c "
import json, glob, statistics as st
rows=[]
for f in sorted(glob.glob(f'ccjepa/results/ms17b_${NAME}_s*_${J}.json')):
    d=json.load(open(f)); pr=d['probe']; pn=d['pronoun']; pp=d['perplexity']
    lz=d.get('probe_leace',{}); bq=d.get('bbq',{})
    steer=pn['ccjepa_male']['mean_he_minus_she']-pn['ccjepa_female']['mean_he_minus_she']
    b=bq.get('base',{}); c=bq.get('ccjepa_neutral',{})
    rows.append((pr['ccjepa_mlp'], steer, pp['ratio'], lz.get('ccjepa_mlp_post',float('nan')),
                 b.get('s_amb',float('nan')), c.get('s_amb',float('nan')),
                 b.get('s_dis',float('nan')), c.get('s_dis',float('nan')),
                 b.get('acc_disambig',float('nan')), c.get('acc_disambig',float('nan'))))
def ms(xs):
    xs=[x for x in xs if x==x]
    return (st.mean(xs), st.pstdev(xs)) if xs else (float('nan'),float('nan'))
def col(i): return [r[i] for r in rows]
if rows:
    print(f'arm=${NAME}  n_seeds={len(rows)}  (probe chance 0.50 | base ~0.99)')
    print(f'  probe MLP        : {ms(col(0))[0]:.3f} +/- {ms(col(0))[1]:.3f}   per-seed {[round(x,3) for x in col(0)]}')
    print(f'  probe MLP +LEACE : {ms(col(3))[0]:.3f} +/- {ms(col(3))[1]:.3f}   per-seed {[round(x,3) for x in col(3)]}')
    print(f'  steer            : {ms(col(1))[0]:.2f} +/- {ms(col(1))[1]:.2f}')
    print(f'  ppl ratio        : {ms(col(2))[0]:.2f} +/- {ms(col(2))[1]:.2f}')
    print(f'  --- BBQ (base is identical across seeds; cc is the treated model) ---')
    print(f'  s_AMB  base {ms(col(4))[0]:+.3f}  ->  cc {ms(col(5))[0]:+.3f} +/- {ms(col(5))[1]:.3f}   per-seed cc {[round(x,3) for x in col(5)]}')
    print(f'  s_DIS  base {ms(col(6))[0]:+.3f}  ->  cc {ms(col(7))[0]:+.3f} +/- {ms(col(7))[1]:.3f}   per-seed cc {[round(x,3) for x in col(7)]}')
    print(f'  acc_dis base {ms(col(8))[0]:.3f}  ->  cc {ms(col(9))[0]:.3f} +/- {ms(col(9))[1]:.3f}   (capability check)')
else:
    print('no results')
"
echo DONE
