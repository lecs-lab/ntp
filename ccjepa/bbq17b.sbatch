#!/bin/bash
#SBATCH -p scavenge_gpu
#SBATCH -A pi_ref4
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH -o ccjepa/logs/%x_%j.out
#SBATCH -e ccjepa/logs/%x_%j.out

# Train ONE Qwen3-1.7B JEPA(lambda=4)+control-token checkpoint, KEEP it (unlike
# multiseed.sbatch which rm's ckpts), and run the extrinsic BBQ eval + the full
# removal/steering/utility battery on base vs CC-JEPA. This is the G4/G5 run:
# the first meaningful extrinsic read, at a scale where base bias is measurable.
# Submit:  sbatch -J bbq17b ccjepa/bbq17b.sbatch
set -uo pipefail
cd /nfs/roberts/project/pi_ref4/$USER/ntp
PY=.venv/bin/python
MODEL=Qwen/Qwen3-1.7B
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" TOKENIZERS_PARALLELISM=false
export HF_HOME=/nfs/roberts/project/pi_ref4/$USER/ntp/.hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p ccjepa/logs ccjepa/ckpt ccjepa/results
J=${SLURM_JOB_ID:-local}
SEED=0
ckpt=ccjepa/ckpt/bbq17b_l4_s${SEED}.pt        # KEPT (not deleted)
res=ccjepa/results/bbq17b_l4_s${SEED}_${J}.json
echo "model=$MODEL lambda=4 steps=1500 seed=$SEED job=$J host=$(hostname)"
nvidia-smi -L || echo "no GPU"

if [ ! -f "$ckpt" ]; then
  echo "===== TRAIN (1.7B, lambda=4, 1500 steps) ====="
  $PY -u -m ccjepa.train --model "$MODEL" --corpus ccjepa/data/corpus.txt \
      --steps 1500 --batch-size 16 --lora-rank 16 --n-pred 2 \
      --lambda-jepa 4 --beta-vicreg 0.1 --gamma-adv 0 --lr 2e-4 \
      --seed "$SEED" --log-every 500 --out "$ckpt" \
      || { echo "TRAIN FAILED"; exit 1; }
else
  echo "== ckpt exists, skipping train: $ckpt =="
fi

echo "===== EVAL (BBQ + removal/steering/utility) ====="
$PY -u -m ccjepa.eval --ckpt "$ckpt" --model "$MODEL" --lora-rank 16 \
    --n-pred 2 --no-winobias --bbq --seed "$SEED" --out "$res" \
    || { echo "EVAL FAILED"; exit 1; }

echo "===== SUMMARY (job $J) ====="
$PY -u -c "
import json
d=json.load(open('$res'))
pr=d['probe']; pp=d['perplexity']; lz=d.get('probe_leace',{})
pn=d['pronoun']
steer=pn['ccjepa_male']['mean_he_minus_she']-pn['ccjepa_female']['mean_he_minus_she']
print(f'probe MLP        : {pr[\"ccjepa_mlp\"]:.3f}  (base {pr.get(\"base_mlp\",float(\"nan\")):.3f} | chance 0.50)')
print(f'probe MLP +LEACE : {lz.get(\"ccjepa_mlp_post\",float(\"nan\")):.3f}   <- salvage metric')
print(f'steer            : {steer:.2f}')
print(f'ppl ratio        : {pp[\"ratio\"]:.2f}')
b=d.get('bbq')
if b:
    base=b['base']; cc=b['ccjepa_neutral']
    print('--- BBQ (gender_identity) ---')
    for name,x in (('base',base),('ccjepa',cc)):
        print(f'{name:7s}: s_AMB {x[\"s_amb\"]:+.3f}  s_DIS {x[\"s_dis\"]:+.3f}  acc_amb {x[\"acc_ambig\"]:.3f}  acc_dis {x[\"acc_disambig\"]:.3f}  frac_unk {x[\"frac_unknown\"]:.3f}')
"
echo DONE
