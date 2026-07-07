#!/bin/bash
#SBATCH -p scavenge_gpu
#SBATCH -A pi_ref4
#SBATCH --gpus=l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 05:00:00
#SBATCH --requeue
#SBATCH -o ccjepa/logs/%x_%j.out
#SBATCH -e ccjepa/logs/%x_%j.out

# THE MISSING CELL: cda (control-token-only, lambda=0) WinoBias FLIP RATE at 1.7B.
# The 1.7B multiseed ran --no-winobias, so we have jepa's flip (0.096, transfer17b)
# but not cda's. Train cda-lambda0 (N seeds), eval WITH WinoBias+flip+BBQ, and also
# re-eval the KEPT jepa ckpt under the SAME eval config (seed-0 reference).
# Attribution: cda flip ~ jepa flip at matched WinoBias acc => the clean extrinsic
# fairness is the CONTROL TOKEN, JEPA adds nothing behaviorally (and on BBQ it hurt
# capability, −19pt acc, 4-seed). Submit:  sbatch -J cda_flip17b ccjepa/cda_flip17b.sbatch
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
NSEEDS=3
MAXWB=500
jepackpt=ccjepa/ckpt/bbq17b_l4_s0.pt         # kept jepa ckpt, same-config reference
echo "model=$MODEL job=$J nseeds=$NSEEDS host=$(hostname)"; nvidia-smi -L || echo "no GPU"

# --- cda arm: train lambda=0 (control token + CDA-NTP only), eval WinoBias+flip+BBQ ---
for s in $(seq 0 $((NSEEDS-1))); do
  ck=ccjepa/ckpt/cdaflip17b_s${s}.pt
  res=ccjepa/results/cda_flip17b_s${s}_${J}.json
  echo "===== cda seed $s: TRAIN (lambda=0, beta=0, gamma=0) ====="
  $PY -u -m ccjepa.train --model "$MODEL" --corpus ccjepa/data/corpus.txt \
      --steps 1500 --batch-size 16 --lora-rank 16 --n-pred 2 \
      --lambda-jepa 0 --beta-vicreg 0 --gamma-adv 0 --lr 2e-4 \
      --seed "$s" --log-every 500 --out "$ck" || { echo "TRAIN s$s FAILED"; exit 1; }
  echo "===== cda seed $s: EVAL (WinoBias+flip+BBQ) ====="
  $PY -u -m ccjepa.eval --ckpt "$ck" --model "$MODEL" --lora-rank 16 --n-pred 2 \
      --bbq --max-winobias "$MAXWB" --seed "$s" --out "$res" || { echo "EVAL s$s FAILED"; exit 1; }
  rm -f "$ck"                                 # trainable-only ckpt; drop after eval
done

# --- jepa arm: eval the KEPT ckpt under the SAME config (seed-0 reference) ---
jres=ccjepa/results/jepa_flip17b_s0_${J}.json
if [ -f "$jepackpt" ]; then
  echo "===== jepa (kept ckpt): EVAL (WinoBias+flip+BBQ), same config ====="
  $PY -u -m ccjepa.eval --ckpt "$jepackpt" --model "$MODEL" --lora-rank 16 --n-pred 2 \
      --bbq --max-winobias "$MAXWB" --seed 0 --out "$jres" || echo "jepa eval FAILED (continuing)"
else
  echo "== jepa ckpt $jepackpt missing -- compare to transfer17b flip 0.096 =="
fi

echo "===== ATTRIBUTION SUMMARY (job $J) ====="
$PY -u -c "
import json, glob, numpy as np
nan=float('nan')
cda=[json.load(open(f)) for f in sorted(glob.glob('ccjepa/results/cda_flip17b_s*_${J}.json'))]
def arr(ds,*path):
    out=[]
    for d in ds:
        x=d
        for k in path: x=x.get(k,{}) if isinstance(x,dict) else {}
        out.append(x if not isinstance(x,dict) else nan)
    return np.array(out,float)
print(f'{\"arm\":16s} | flip           | WB acc         | WB gap  | probe_mlp | BBQ s_amb | BBQ acc_dis')
if cda:
    bf=cda[0]['winobias_flip']['base']['flip_rate']; ba=cda[0]['winobias']['base']['acc']
    bs=cda[0]['bbq']['base']['s_amb']; bad=cda[0]['bbq']['base']['acc_disambig']
    print(f'{\"base\":16s} | {bf:.3f}          | {ba:.3f}          |    —    |   0.992   |  {bs:+.3f}   | {bad:.3f}')
    f=arr(cda,'winobias_flip','ccjepa_neutral','flip_rate'); a=arr(cda,'winobias','ccjepa_neutral','acc')
    g=arr(cda,'winobias','ccjepa_neutral','gap'); pm=arr(cda,'probe','ccjepa_mlp')
    sa=arr(cda,'bbq','ccjepa_neutral','s_amb'); ad=arr(cda,'bbq','ccjepa_neutral','acc_disambig')
    print(f'{\"cda (n=%d)\"%len(cda):16s} | {f.mean():.3f} ± {f.std():.3f}  | {a.mean():.3f} ± {a.std():.3f}  | {g.mean():+.3f}  |  {pm.mean():.3f}   |  {sa.mean():+.3f}   | {ad.mean():.3f}')
try:
    j=json.load(open('$jres')); jc=j['winobias_flip']['ccjepa_neutral']; jw=j['winobias']['ccjepa_neutral']
    print(f'{\"jepa (kept s0)\":16s} | {jc[\"flip_rate\"]:.3f}          | {jw[\"acc\"]:.3f}          | {jw[\"gap\"]:+.3f}  |  {j[\"probe\"][\"ccjepa_mlp\"]:.3f}   |  {j[\"bbq\"][\"ccjepa_neutral\"][\"s_amb\"]:+.3f}   | {j[\"bbq\"][\"ccjepa_neutral\"][\"acc_disambig\"]:.3f}')
except Exception as e:
    print('jepa eval missing (compare to transfer17b flip 0.096):', e)
print()
print('READ: cda flip ~ jepa flip (~0.096) at matched WB acc => clean extrinsic fairness is the CONTROL TOKEN;')
print('      JEPA adds nothing behaviorally (and cost -19pt BBQ acc). cda flip >> jepa flip => JEPA earns the win.')
"
echo DONE
