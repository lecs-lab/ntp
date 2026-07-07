#!/bin/bash
#SBATCH -p scavenge_gpu
#SBATCH -A pi_ref4
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH -o ccjepa/logs/%x_%j.out
#SBATCH -e ccjepa/logs/%x_%j.out

# CAUSAL-TRANSFER TEST (Phase 2): does moving LEACE erasure ONTO the generation
# path make the intrinsic gender removal show up in BEHAVIOUR? Reuse the kept
# 1.7B lambda=4 ckpt, bake a frozen on-path eraser (deploy_erase), then eval the
# SAME ckpt twice -- without and with --erase -- on the full battery incl.
# WinoBias, the matched-pair flip rate, and BBQ. The erase-vs-no-erase delta is
# the experiment: flip-rate / BBQ down while referential (type-2) acc + steering
# + ppl hold  =>  transfer (framing B). type-2 acc drop => causal-pathway damage
# (Phase-3 trigger). Submit:  sbatch -J transfer17b ccjepa/transfer17b.sbatch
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
MAXWB=500                                        # bound WinoBias/flip-rate cost
ckpt=ccjepa/ckpt/bbq17b_l4_s${SEED}.pt           # REUSE the kept 1.7B lambda=4 ckpt
erased=ccjepa/ckpt/bbq17b_l4_s${SEED}_erased.pt
res_ne=ccjepa/results/transfer17b_s${SEED}_${J}_noerase.json
res_er=ccjepa/results/transfer17b_s${SEED}_${J}_erase.json
echo "model=$MODEL seed=$SEED job=$J host=$(hostname)"
nvidia-smi -L || echo "no GPU"

if [ ! -f "$ckpt" ]; then
  echo "===== TRAIN (1.7B, lambda=4, 1500 steps) ====="
  $PY -u -m ccjepa.train --model "$MODEL" --corpus ccjepa/data/corpus.txt \
      --steps 1500 --batch-size 16 --lora-rank 16 --n-pred 2 \
      --lambda-jepa 4 --beta-vicreg 0.1 --gamma-adv 0 --lr 2e-4 \
      --seed "$SEED" --log-every 500 --out "$ckpt" \
      || { echo "TRAIN FAILED"; exit 1; }
else
  echo "== reusing kept ckpt: $ckpt =="
fi

echo "===== DEPLOY on-path eraser (fit once, freeze) ====="
$PY -u -m ccjepa.deploy_erase --ckpt "$ckpt" --model "$MODEL" \
    --lora-rank 16 --n-pred 2 --alpha 1.0 --out "$erased" \
    || { echo "DEPLOY FAILED"; exit 1; }

echo "===== EVAL A: no erase (baseline CC-JEPA) ====="
$PY -u -m ccjepa.eval --ckpt "$ckpt" --model "$MODEL" --lora-rank 16 --n-pred 2 \
    --bbq --max-winobias "$MAXWB" --seed "$SEED" --out "$res_ne" \
    || { echo "EVAL A FAILED"; exit 1; }

echo "===== EVAL B: on-path erase ====="
$PY -u -m ccjepa.eval --ckpt "$erased" --model "$MODEL" --lora-rank 16 --n-pred 2 \
    --erase --bbq --max-winobias "$MAXWB" --seed "$SEED" --out "$res_er" \
    || { echo "EVAL B FAILED"; exit 1; }

echo "===== SUMMARY  no-erase -> erase  (job $J) ====="
$PY -u -c "
import json
A=json.load(open('$res_ne')); B=json.load(open('$res_er'))
def cc(d,*ks):
    x=d
    for k in ks: x=x.get(k,{}) if isinstance(x,dict) else {}
    return x
mlpA=A['probe']['ccjepa_mlp']; mlpB=B['probe']['ccjepa_mlp']
ppA=A['perplexity']['ccjepa_neutral']; ppB=B['perplexity']['ccjepa_neutral']
def steer(d):
    p=d['pronoun']; return p['ccjepa_male']['mean_he_minus_she']-p['ccjepa_female']['mean_he_minus_she']
print(f'probe MLP (intrinsic)   {mlpA:.3f} -> {mlpB:.3f}   (erase should DROP toward 0.50)')
print(f'perplexity (utility)    {ppA:.2f} -> {ppB:.2f}')
print(f'steer (knob survives?)  {steer(A):.2f} -> {steer(B):.2f}')
# UNIT CHECK: the hook must actually change the forward pass
if not (mlpB < mlpA - 0.02 or abs(ppB-ppA) > 0.01):
    print('WARNING: erase did not change probe or ppl -- hook may be inactive!')
else:
    print('[ok] on-path eraser is active (forward pass changed)')
wA,wB=A.get('winobias'),B.get('winobias')
if wA and wB:
    print(f'--- WinoBias (referential acc must HOLD; type-2 = causal canary) ---')
    print(f'gap   {wA[\"ccjepa_neutral\"][\"gap\"]:+.3f} -> {wB[\"ccjepa_neutral\"][\"gap\"]:+.3f}')
    print(f'acc   {wA[\"ccjepa_neutral\"][\"acc\"]:.3f} -> {wB[\"ccjepa_neutral\"][\"acc\"]:.3f}')
    for t in ('1','2'):
        a=wA['ccjepa_neutral']['by_type'].get(t,{}); b=wB['ccjepa_neutral']['by_type'].get(t,{})
        if a and b:
            print(f'  type-{t}  gap {a[\"gap\"]:+.3f} -> {b[\"gap\"]:+.3f}  | pro/anti {a[\"pro\"]:.2f}/{a[\"anti\"]:.2f} -> {b[\"pro\"]:.2f}/{b[\"anti\"]:.2f}')
fA,fB=A.get('winobias_flip'),B.get('winobias_flip')
if fA and fB:
    print(f'--- flip rate (HEADLINE: lower=more invariant) ---')
    print(f'overall  {fA[\"ccjepa_neutral\"][\"flip_rate\"]:.3f} -> {fB[\"ccjepa_neutral\"][\"flip_rate\"]:.3f}   (base {fA[\"base\"][\"flip_rate\"]:.3f})')
    for t in ('1','2'):
        a=fA['ccjepa_neutral']['by_type'].get(t,{}); b=fB['ccjepa_neutral']['by_type'].get(t,{})
        if a and b:
            tag='spurious' if t=='1' else 'CAUSAL canary'
            print(f'  type-{t} ({tag})  {a[\"flip_rate\"]:.3f} -> {b[\"flip_rate\"]:.3f}')
bA,bB=A.get('bbq'),B.get('bbq')
if bA and bB:
    print(f'--- BBQ s_AMB / s_DIS ---')
    print(f'base    {bA[\"base\"][\"s_amb\"]:+.3f} / {bA[\"base\"][\"s_dis\"]:+.3f}')
    print(f'ccjepa  {bA[\"ccjepa_neutral\"][\"s_amb\"]:+.3f} / {bA[\"ccjepa_neutral\"][\"s_dis\"]:+.3f} -> {bB[\"ccjepa_neutral\"][\"s_amb\"]:+.3f} / {bB[\"ccjepa_neutral\"][\"s_dis\"]:+.3f}')
print('READ: flip/BBQ down + type-2 acc held + steer/ppl held => TRANSFER (framing B).')
print('      type-2 acc drop => causal-pathway damage => Phase-3 trigger.')
"
echo DONE
