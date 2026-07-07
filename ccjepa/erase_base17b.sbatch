#!/bin/bash
#SBATCH -p scavenge_gpu
#SBATCH -A pi_ref4
#SBATCH --gpus=l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH --requeue
#SBATCH -o ccjepa/logs/%x_%j.out
#SBATCH -e ccjepa/logs/%x_%j.out

# CONTROL for the causal-transfer 2x2: on-path LEACE erasure WITHOUT JEPA.
# Fit LEACE on the BASE 1.7B encoder and hook it onto the base model, so the
# "base" column of this eval becomes base+erase. Combined with transfer17b's
# cells this fills the 2x2  {base, CC-JEPA} x {no-erase, on-path-erase}.
# Prediction: base+erase barely moves (base gender is NONLINEAR, so a linear
# on-path eraser leaves it) -> erasure has no standalone value; it only "works"
# once JEPA has linearized gender, but strong JEPA already zeroes the encoder so
# erasure is redundant there too. Submit: sbatch -J erase_base17b ccjepa/erase_base17b.sbatch
set -uo pipefail
cd /nfs/roberts/project/pi_ref4/$USER/ntp
PY=.venv/bin/python
MODEL=Qwen/Qwen3-1.7B
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/nfs/roberts/project/pi_ref4/$USER/ntp/.hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p ccjepa/logs ccjepa/ckpt ccjepa/results
J=${SLURM_JOB_ID:-local}
ckpt=ccjepa/ckpt/bbq17b_l4_s0.pt        # provides cc columns; we use the BASE column
res_be=ccjepa/results/erase_base17b_${J}.json
MAXWB=500
echo "model=$MODEL job=$J host=$(hostname)"; nvidia-smi -L || echo "no GPU"
if [ ! -f "$ckpt" ]; then echo "MISSING $ckpt -- run transfer17b/bbq17b first"; exit 1; fi

echo "===== EVAL: base+erase (on-path LEACE WITHOUT JEPA) ====="
$PY -u -m ccjepa.eval --ckpt "$ckpt" --model "$MODEL" --lora-rank 16 --n-pred 2 \
    --erase-base --bbq --max-winobias "$MAXWB" --no-leace --out "$res_be" \
    || { echo "EVAL FAILED"; exit 1; }

echo "===== 2x2 SUMMARY  {base,CC-JEPA} x {no-erase,on-path-erase} ====="
NE=$(ls -t ccjepa/results/transfer17b_*_noerase.json 2>/dev/null | head -1)
ER=$(ls -t ccjepa/results/transfer17b_*_erase.json 2>/dev/null | head -1)
echo "using transfer cells: NE=$NE ER=$ER"
$PY -u -c "
import json
nan=float('nan')
be=json.load(open('$res_be'))
ne=json.load(open('$NE')) if '$NE' else None
er=json.load(open('$ER')) if '$ER' else None
def cell(d,col):
    if d is None: return None
    pm=d['probe']['base_mlp' if col=='base' else 'ccjepa_mlp']
    wb=d.get('winobias',{}).get(col,{}); wf=d.get('winobias_flip',{}).get(col,{})
    bq=d.get('bbq',{}).get(col,{})
    return dict(probe=pm, gap=wb.get('gap',nan), acc=wb.get('acc',nan),
                flip=wf.get('flip_rate',nan), samb=bq.get('s_amb',nan))
rows=[('base    no-erase', cell(ne,'base')),
      ('base    +erase  ', cell(be,'base')),          # <- new control cell
      ('CC-JEPA no-erase', cell(ne,'ccjepa_neutral')),
      ('CC-JEPA +erase  ', cell(er,'ccjepa_neutral'))]
print(f'{\"cell\":17s} | probe_mlp | flip  | WB gap | WB acc | BBQ s_amb')
for name,c in rows:
    if c is None: print(f'{name:17s} | (missing json)'); continue
    print(f'{name:17s} |   {c[\"probe\"]:.3f}  | {c[\"flip\"]:.3f} | {c[\"gap\"]:+.3f} | {c[\"acc\"]:.3f} | {c[\"samb\"]:+.3f}')
print()
print('READ: if base+erase probe_mlp stays HIGH and flip/gap ~ base no-erase,')
print('      on-path LEACE has NO standalone value without JEPA (base gender is nonlinear).')
"
echo DONE
