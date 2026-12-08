#!/bin/bash
# Native Odia training. 1) val-only sweep (seed 42), 2) chosen config + efficient-pick baseline x 3 seeds with one test eval each.
# Usage: PY=/path/to/python ./run_native.sh   (expects data/native_train.jsonl and data/native_test.jsonl from convert_native.py)
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
TR=data/native_train.jsonl; TE=data/native_test.jsonl
for cfg in "2e-5 15 32" "2e-5 30 16" "5e-5 30 16" "5e-5 30 32" "1e-4 30 16" "1e-4 30 32" "3e-5 40 16"; do
  set -- $cfg
  $PY train_native.py --train $TR --test $TE --out results/sweep/lr$1_ep$2_bs$3 --lr $1 --epochs $2 --batch $3 --no_test
done
BEST=$($PY - <<'PY'
import json,glob
r=[json.load(open(f)) for f in glob.glob("results/sweep/*/val_only.json")]
b=max(r,key=lambda x:x["best_epoch"]["val_f1"]); print(b["lr"],b["epochs"],b["batch"])
PY
)
echo "SELECTED (by val F1): $BEST"
set -- $BEST
for seed in 42 43 44; do
  $PY train_native.py --train $TR --test $TE --out results/native_selected_seed$seed --lr $1 --epochs $2 --batch $3 --seed $seed
  [ $seed = 42 ] || rm -rf results/native_selected_seed$seed/best_model
  $PY train_native.py --train $TR --test $TE --out results/native_efficientpick_seed$seed --lr 2e-5 --epochs 15 --batch 32 --seed $seed
  rm -rf results/native_efficientpick_seed$seed/best_model
done
echo DONE
