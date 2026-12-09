#!/bin/bash
# Ablations of the best-looking DDPM config (cosine): EMA off, no horizontal flip, no attention; plus extra seeds.
# Each run = same STEPS/batch as the main runs (about 1.2 h each on a free T4), resumable like run_queue.sh.
# Launch:  nohup bash run_ablations.sh > ablations.log 2>&1 &
# Pick a subset with:  ONLY="noema noflip" bash run_ablations.sh      (default: all)
cd /content/project32 || exit 1
STEPS=${STEPS:-10000}
ONLY=${ONLY:-"noema noflip noattn seed1 seed2"}
run () {  # name, extra args...
  name=$1; shift
  [ -f runs/$name/DONE ] && { echo "skip $name (done)"; return; }
  echo "=== $name $(date +%T)"
  python src/train.py --steps $STEPS --batch 64 --save_every 500 --log_every 250 --resume --out runs/$name "$@" \
    && touch runs/$name/DONE \
    && python src/evaluate.py --ckpt runs/$name/ckpt.pt --sampler ddim --steps 50 --n 1643 --name ${name}_ddim50 --skip_kid 2>&1 | tail -3
}
for v in $ONLY; do
  case $v in
    noema)  run cosine_noema  --objective ddpm --schedule cosine --seed 0 --no_ema ;;
    noflip) run cosine_noflip --objective ddpm --schedule cosine --seed 0 --no_flip ;;
    noattn) run cosine_noattn --objective ddpm --schedule cosine --seed 0 --no_attn ;;
    seed1)  run cosine_s1 --objective ddpm --schedule cosine --seed 1 ;;
    seed2)  run cosine_s2 --objective ddpm --schedule cosine --seed 2 ;;
  esac
done
python src/aggregate.py
echo "ABLATIONS DONE $(date +%T)"
