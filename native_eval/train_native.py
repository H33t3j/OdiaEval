"""Native Odia NER training (DTSC422 project component).
Fresh ai4bharat/IndicBERTv2-MLM-only, fine-tuned only on the native Odia train file.
Validation = 10% of native train, stratified by has-entity, fixed split seed. Native test used once, after training."""
import argparse, json, os, time, random, shutil
import numpy as np, torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer,
                          DataCollatorForTokenClassification, set_seed)
from seqeval.metrics import f1_score, precision_score, recall_score
from ner_common import LABELS, LABEL2ID, load_ner, tag_counts, predict, scores, bootstrap_ci, write_predictions

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True); ap.add_argument("--test", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default="ai4bharat/IndicBERTv2-MLM-only")
ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--batch", type=int, default=32); ap.add_argument("--max_length", type=int, default=128)
ap.add_argument("--val_frac", type=float, default=0.10); ap.add_argument("--split_seed", type=int, default=42)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--no_test", action="store_true", help="sweep mode: skip test eval and model save")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); set_seed(a.seed)

full = load_ner(a.train)
strat = [int(any(t != "O" for t in r["ner"])) for r in full]
tr_idx, va_idx = train_test_split(range(len(full)), test_size=a.val_frac, random_state=a.split_seed, stratify=strat)
train_rows, val_rows = [full[i] for i in tr_idx], [full[i] for i in va_idx]

tok = AutoTokenizer.from_pretrained(a.model)  # re-downloaded pre-trained weights; no earlier fine-tuned model
model = AutoModelForTokenClassification.from_pretrained(a.model, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)

def enc(ex):
    e = tok(ex["words"], is_split_into_words=True, truncation=True, max_length=a.max_length)
    labs = []
    for i, tags in enumerate(ex["ner"]):
        prev, li = None, []
        for w in e.word_ids(batch_index=i):
            li.append(-100 if w is None or w == prev else LABEL2ID[tags[w]]); prev = w
        labs.append(li)
    e["labels"] = labs; return e
mk = lambda rows: Dataset.from_list([{"words": r["words"], "ner": r["ner"]} for r in rows]).map(enc, batched=True, remove_columns=["words", "ner"])
ds_tr, ds_va = mk(train_rows), mk(val_rows)

def cm(p):
    pr = np.argmax(p.predictions, 2); g, q = [], []
    for x, y in zip(pr, p.label_ids):
        g.append([LABELS[j] for i, j in zip(x, y) if j != -100]); q.append([LABELS[i] for i, j in zip(x, y) if j != -100])
    return {"precision": precision_score(g, q, zero_division=0), "recall": recall_score(g, q, zero_division=0), "f1": f1_score(g, q, zero_division=0)}

args = TrainingArguments(output_dir=f"{a.out}/ckpt", num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=64, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=1, save_only_model=True, load_best_model_at_end=True, metric_for_best_model="f1", greater_is_better=True,
        logging_strategy="epoch", report_to="none", seed=a.seed, fp16=torch.cuda.is_available())
tr = Trainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va,
             data_collator=DataCollatorForTokenClassification(tok), compute_metrics=cm)
t0 = time.time(); out = tr.train(); mins = (time.time() - t0) / 60
st = tr.state
curve = [{"epoch": h["epoch"], "val_f1": round(100 * h["eval_f1"], 2)} for h in st.log_history if "eval_f1" in h]
best_epoch = max(curve, key=lambda c: c["val_f1"])

if a.no_test:
    json.dump({"lr": a.lr, "epochs": a.epochs, "batch": a.batch, "seed": a.seed, "val_curve": curve, "best_epoch": best_epoch,
               "train_minutes": round(mins, 2)}, open(f"{a.out}/val_only.json", "w"), indent=2)
    shutil.rmtree(f"{a.out}/ckpt", ignore_errors=True); print("VAL", a.lr, a.epochs, a.batch, best_epoch); raise SystemExit
# ---- single, final evaluation on the untouched native test set ----
test_rows = load_ner(a.test)
p_te, ntr = predict(tr.model, tok, test_rows, a.max_length)
g_te = [r["ner"] for r in test_rows]
res = {"model": a.model, "group": 2, "task": "NER (PER/LOC/ORG, BIO)",
       "settings": {"epochs": a.epochs, "learning_rate": a.lr, "batch_size": a.batch, "max_length": a.max_length,
                    "optimizer": "AdamW (HF default), linear decay, no warmup", "weight_decay": 0.0, "fp16": args.fp16,
                    "seed": a.seed, "val_split": f"{int(a.val_frac*100)}% of native train, stratified by has-entity, split_seed={a.split_seed}",
                    "model_selection": "best val entity-F1 over epochs (test never used)"},
       "counts": {"train": tag_counts(train_rows), "val": tag_counts(val_rows), "test": tag_counts(test_rows)},
       "train_minutes": round(mins, 2), "train_loss": round(out.training_loss, 4), "val_curve": curve, "best_epoch": best_epoch,
       "val": scores([r["ner"] for r in val_rows], predict(tr.model, tok, val_rows, a.max_length)[0]),
       "test": scores(g_te, p_te) | {"F1_95CI": bootstrap_ci(g_te, p_te), "truncated_sentences": ntr}}
for src in sorted({r["source"] for r in test_rows if r["source"]}):
    idx = [i for i, r in enumerate(test_rows) if r["source"] == src]
    res[f"test[{src}]"] = scores([g_te[i] for i in idx], [p_te[i] for i in idx]) | {"sentences": len(idx)}
write_predictions(f"{a.out}/native_test_predictions.csv", test_rows, p_te)
json.dump(res, open(f"{a.out}/results.json", "w"), indent=2, ensure_ascii=False)
tr.save_model(f"{a.out}/best_model"); tok.save_pretrained(f"{a.out}/best_model")
shutil.rmtree(f"{a.out}/ckpt", ignore_errors=True)
print(json.dumps(res, indent=2, ensure_ascii=False))
