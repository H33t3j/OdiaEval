#!/bin/bash
# Task 3 fair comparison: train on native Odia with exactly the Task 1 (Naamapadam) training settings.
# Only the training data changes. Same preprocessing, lr, batch, epochs, max length, seed, optimizer
# (AdamW, linear decay, no warmup, fp16) and checkpoint selection (best val entity F1).
# Validation = 10% of the native train pool; native test is used once, after training.
# Usage: PY=/path/to/python ./run_task1_settings.sh   (expects data/ from convert_native.py)
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
TR=data/native_train.jsonl; TE=data/native_test.jsonl
# Task 1 selected model (efficient pick): 10 epochs, lr 2e-5, batch 32, max length 128, seed 42
$PY train_native.py --train $TR --test $TE --out results/task1_settings_efficient_pick \
    --epochs 10 --lr 2e-5 --batch 32 --max_length 128 --seed 42
# Task 1 first run, for reference: 5 epochs, lr 2e-5, batch 16, max length 256, seed 42
$PY train_native.py --train $TR --test $TE --out results/task1_settings_first_run \
    --epochs 5 --lr 2e-5 --batch 16 --max_length 256 --seed 42
rm -rf results/task1_settings_*/best_model
