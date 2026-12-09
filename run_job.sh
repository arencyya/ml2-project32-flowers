#!/bin/bash
# One job per Colab account (free T4, ~1.5 h per run incl. evaluation). Resumable; safe to re-launch.
# Usage:  nohup bash run_job.sh flow_s1 flow_s2 > job.log 2>&1 &
# Names:  cosine_s1 cosine_s2 linear_s1 linear_s2 flow_s1 flow_s2   (train 10k steps + test-set evaluation)
#         qeval   (needs runs/linear_s0/ckpt.pt and runs/flow_s0/ckpt.pt, see restore_and_eval.sh):
#                 linear DDIM-250 and flow Euler-100, N=1643, FID only
# /content/results_<first-name>.zip (small: json/png/log only) is refreshed after every finished item.
cd /content/project32 || exit 1
STEPS=${STEPS:-10000}
train_eval () {  # name objective schedule seed sampler steps
  name=$1; obj=$2; sch=$3; seed=$4; smp=$5; st=$6
  if [ ! -f runs/$name/DONE ]; then
    echo "=== train $name $(date +%T)"
    python src/train.py --steps $STEPS --batch 64 --save_every 500 --log_every 250 --resume \
      --out runs/$name --objective $obj --schedule $sch --seed $seed && touch runs/$name/DONE || return 1
  fi
  [ -f outputs/eval/${name}_${smp}${st}.json ] || \
    python src/evaluate.py --ckpt runs/$name/ckpt.pt --sampler $smp --steps $st --n 1643 \
      --name ${name}_${smp}${st} --skip_kid 2>&1 | tail -2
}
for v in "$@"; do
  case $v in
    cosine_s1) train_eval cosine_s1 ddpm cosine 1 ddim 50 ;;
    cosine_s2) train_eval cosine_s2 ddpm cosine 2 ddim 50 ;;
    linear_s1) train_eval linear_s1 ddpm linear 1 ddim 50 ;;
    linear_s2) train_eval linear_s2 ddpm linear 2 ddim 50 ;;
    flow_s1)   train_eval flow_s1 flow cosine 1 euler 20 ;;
    flow_s2)   train_eval flow_s2 flow cosine 2 euler 20 ;;
    qeval)
      [ -f outputs/eval/linear_s0_ddim250.json ] || python src/evaluate.py --ckpt runs/linear_s0/ckpt.pt --sampler ddim --steps 250 --n 1643 --name linear_s0_ddim250 --skip_kid 2>&1 | tail -2
      [ -f outputs/eval/flow_s0_euler100.json ] || python src/evaluate.py --ckpt runs/flow_s0/ckpt.pt --sampler euler --steps 100 --n 1643 --name flow_s0_euler100 --skip_kid 2>&1 | tail -2 ;;
  esac
  zip -rq /content/results_${1}.zip outputs/eval runs/*/log.csv runs/*/args.json 2>/dev/null   # refreshed after every item
done
echo "JOB DONE $* $(date +%T)"
