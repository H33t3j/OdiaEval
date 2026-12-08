# Native Odia NER evaluation

This folder measures how well an Odia NER model trained on Naamapadam (a benchmark built largely from translated text) handles natively written Odia, and how much better a model does when it is trained on native Odia instead.

Both models are `ai4bharat/IndicBERTv2-MLM-only` fine-tuned for PER / LOC / ORG tagging in BIO format. Scores are entity-level F1 from seqeval, with 95% bootstrap confidence intervals (2,000 resamples).

## Findings

**1. The translationese gap is large.** The best Naamapadam model (10 epochs, lr 2e-5, batch 32, checkpoint chosen on validation) loses about 32 F1 points when moved from the Naamapadam test set to native Odia text.

| Test set | Sentences | P | R | F1 | 95% CI |
|---|---|---|---|---|---|
| Naamapadam test | 994 | 43.54 | 38.55 | 40.89 | 36.66 to 45.09 |
| Native Odia test | 450 | 19.35 | 5.69 | 8.80 | 4.46 to 13.84 |
| **Gap** | | | | **+32.09** | **+25.66 to +38.43** |

The drop is mostly recall: the model finds fewer than 6% of native entities. Person names suffer most (PER F1 38.45 on Naamapadam, 0.00 on native), followed by locations (55.06 to 16.60) and organisations (28.57 to 10.99).

Note: this checkpoint scores 40.89 on Naamapadam test when re-evaluated here, not the 41.50 reported in the earlier hyperparameter grid.

**2. Training on native data closes most of the gap.** A fresh IndicBERTv2 trained only on the native training set (about 900 sentences) reaches about 51 F1 on the native test set, against 8.80 for the Naamapadam model.

| Model, evaluated on native test | Seed 42 | Seed 43 | Seed 44 | Mean ± SD |
|---|---|---|---|---|
| Native-trained, lr 5e-5, batch 16, 30 epochs | 51.81 | 49.65 | 50.89 | 50.78 ± 1.08 |
| Native-trained with the Naamapadam settings (lr 2e-5, batch 32, 15 epochs) | 19.83 | 24.48 | 20.00 | 21.44 ± 2.64 |

The settings were chosen on a 10% validation split of the native training data (sweep in `results/sweep_val.json`). The native test set was used once per seed, after training. The Naamapadam settings underfit this small dataset, so the learning rate and number of epochs matter a lot here.

**3. With the exact Task 1 settings, native training fails.** For a fair comparison, a fresh IndicBERTv2 was trained on native data with everything from Task 1 kept the same: preprocessing, learning rate, batch size, epochs, maximum length, seed, optimizer and checkpoint selection (best validation entity F1). Only the training data changed. Validation is 10% of the native training pool (810 train / 90 validation sentences), and the native test set is unchanged.

| Task 1 settings, trained on native, evaluated on native test | Best epoch (val F1) | P | R | F1 |
|---|---|---|---|---|
| Selected model: lr 2e-5, batch 32, 10 epochs, max length 128, seed 42 | 8 (44.16) | 21.05 | 1.52 | 2.83 |
| First run: lr 2e-5, batch 16, 5 epochs, max length 256, seed 42 | 5 (7.41) | 14.29 | 0.19 | 0.37 |

With only about 260 optimizer steps, the model tags almost every word as O. So the Naamapadam recipe does not carry over to a small native set: under identical settings, native training (2.83) is no better than the zero-shot Naamapadam model (8.80), and the 51.81 above depends on settings tuned for small data.

## Files

| File | What it does |
|---|---|
| `convert_native.py` | Converts the native annotations (raw text with character-span entities) into word-level BIO tags, tokenised the same way as Naamapadam |
| `ner_common.py` | Shared helpers: data loading, word-level prediction, seqeval scores, bootstrap CIs |
| `eval_zeroshot.py` | Evaluates a Naamapadam checkpoint on both test sets and computes the gap |
| `train_native.py` | Fine-tunes a fresh IndicBERTv2 on native train, selects the epoch on validation, tests once |
| `run_native.sh` | Runs the validation sweep, then the chosen settings and the Naamapadam settings for seeds 42, 43 and 44 |
| `run_task1_settings.sh` | Finding 3, native training with the exact Task 1 settings |
| `results/translationese_gap.json` | Finding 1, with per-type and per-source scores |
| `results/native_trained/` | Finding 2, native-trained model, one file per seed |
| `results/benchmark_config_on_native/` | Finding 2, Naamapadam settings trained on native data, one file per seed |
| `results/sweep_val.json` | Validation F1 for each setting in the sweep |
| `results/task1_settings_on_native/` | Finding 3, one file per Task 1 setting |

## Reproducing

The native Odia data is not included because it has not been publicly released. With the native NER files and the Naamapadam Odia test set available:

```bash
pip install -r requirements.txt
mkdir -p data
python convert_native.py <native_train_ner.jsonl> data/native_train.jsonl
python convert_native.py <native_test_ner.jsonl> data/native_test.jsonl
python eval_zeroshot.py --ckpt <naamapadam_checkpoint> --bench_test <naamapadam_or_test.jsonl> --native_test data/native_test.jsonl --out results/zeroshot
./run_native.sh
./run_task1_settings.sh
```

Training ran on one RTX A4500 (20 GB). Each native training run takes about 1 to 2 minutes. `run_native.sh` writes to `results/sweep/` and `results/native_*_seed*/`; the files in `results/` here are those outputs, renamed.
