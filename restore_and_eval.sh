#!/bin/bash
# Run on a fresh Colab/Kaggle GPU machine after uploading: project32.zip (code), save.zip, final_flow.zip.
# 1) unpack code + saved weights, 2) rebuild data cache, 3) evaluate all trained models + step sweeps, 4) summary table.
# Launch detached:  nohup bash restore_and_eval.sh > eval_queue.log 2>&1 &     Watch: tail -3 eval_queue.log
# Safe to re-run: finished evaluations (existing outputs/eval/NAME.json) are skipped.
set -u
ROOT=${ROOT:-/content/project32}
mkdir -p $ROOT && cd $ROOT || exit 1
if [ ! -d src ]; then unzip -oq /content/project32*.zip -d $ROOT; fi
pip install -q torchmetrics torch-fidelity 2>&1 | tail -1
[ -f data/split_seed0.json ] || python src/data.py 2>&1 | tail -3
# weights: save.zip has save/runs/{cosine_s0,linear_s0}_ckpt_ema_only.pt, final_flow.zip has final/runs/flow_s0_ckpt_ema_only.pt
for z in /content/save.zip /content/final_flow.zip; do [ -f "$z" ] && unzip -oq "$z" -d /content/unz; done
for n in cosine_s0 linear_s0 flow_s0; do
  src=$(ls /content/unz/*/runs/${n}_ckpt_ema_only.pt 2>/dev/null | head -1)
  if [ -n "$src" ]; then mkdir -p runs/$n; cp "$src" runs/$n/ckpt.pt; fi
done
ev () {  # name ckpt sampler steps [extra]
  name=$1; ck=$2; s=$3; st=$4; shift 4
  [ -f outputs/eval/$name.json ] && { echo "skip $name"; return; }
  [ -f $ck ] || { echo "missing $ck"; return; }
  echo "=== $name $(date +%T)"
  python src/evaluate.py --ckpt $ck --sampler $s --steps $st --n 1643 --name $name "$@" 2>&1 | tail -3
}
# main comparison (idle GPU -> valid timing), then step sweeps
ev cosine_s0_ddim50 runs/cosine_s0/ckpt.pt ddim 50
ev linear_s0_ddim50 runs/linear_s0/ckpt.pt ddim 50
ev flow_s0_euler20  runs/flow_s0/ckpt.pt  euler 20
for st in 10 20 100; do ev cosine_s0_ddim$st runs/cosine_s0/ckpt.pt ddim $st --skip_kid; done
for st in 5 10 50;   do ev flow_s0_euler$st  runs/flow_s0/ckpt.pt  euler $st --skip_kid; done
for st in 10 20 100; do ev linear_s0_ddim$st runs/linear_s0/ckpt.pt ddim $st --skip_kid; done
python src/aggregate.py
echo "EVAL DONE $(date +%T)"
