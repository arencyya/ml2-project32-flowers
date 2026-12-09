#!/bin/bash
# Detached experiment queue: survives browser/internet loss. Safe to re-launch: finished runs are skipped,
# interrupted runs resume from their last checkpoint (saved every 500 steps).
# Launch:  nohup bash run_queue.sh > queue.log 2>&1 &
# Watch:   tail -3 queue.log ; ls runs/*/DONE
cd /content/project32 || exit 1
STEPS=${STEPS:-10000}
run () {  # name, extra args...
  name=$1; shift
  [ -f runs/$name/DONE ] && { echo "skip $name (done)"; return; }
  echo "=== $name $(date +%T)"
  python src/train.py --steps $STEPS --batch 64 --save_every 500 --log_every 250 --resume --out runs/$name "$@" \
    && touch runs/$name/DONE
}
run cosine_s0 --objective ddpm --schedule cosine --seed 0
run linear_s0 --objective ddpm --schedule linear --seed 0
run flow_s0   --objective flow --seed 0
echo "ALL DONE $(date +%T)"
