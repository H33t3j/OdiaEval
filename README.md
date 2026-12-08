# Odia NER

Named entity recognition (PER / LOC / ORG) for Odia with IndicBERTv2, trained on the Naamapadam benchmark and tested on natively written Odia text.

## Contents

| Path | What it is |
|---|---|
| `first_assignment_NLP.ipynb` | Fine-tuning IndicBERTv2 on Naamapadam Odia |
| `testset_translationese_gap.py` | First comparison of Naamapadam test against the native Odia test set |
| [`native_eval/`](native_eval/) | Native Odia evaluation with the selected Naamapadam model, plus a model trained only on native data |

## Main results

See [`native_eval/README.md`](native_eval/README.md) for details.

- The selected Naamapadam model scores 40.89 F1 on Naamapadam test but 8.80 on native Odia test, a gap of +32.09 F1 (95% CI +25.66 to +38.43).
- A fresh IndicBERTv2 trained only on about 900 native sentences reaches 50.78 ± 1.08 F1 on native test over 3 seeds.
- With the exact Task 1 training settings (lr 2e-5, batch 32, 10 epochs, max length 128, seed 42), a model trained on native data reaches only 2.83 F1 on native test, so those settings underfit the small native set.
