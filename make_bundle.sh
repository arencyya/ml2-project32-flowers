#!/bin/bash
# Pack everything needed to continue on ANOTHER Colab account into /content/bundle.zip:
# all results (outputs/), training logs, and the checkpoints of UNFINISHED runs (so training resumes with --resume).
# Restore on the new account: upload bundle.zip, then  unzip -oq /content/bundle.zip -d /content/project32
cd /content/project32 || exit 1
list="outputs"
for d in runs/*/; do n=${d%/}; [ -f $n/ckpt.pt ] && [ -f $n/log.csv ] && [ ! -f $n/DONE ] && list="$list $n/ckpt.pt"; done
rm -f /content/bundle.zip
zip -rq /content/bundle.zip $list runs/*/log.csv runs/*/args.json runs/*/DONE 2>/dev/null
ls -la /content/bundle.zip; echo "in bundle: $list"
