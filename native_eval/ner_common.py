"""Shared helpers for OdiaEval NER: data loading, word-level prediction, seqeval metrics, bootstrap."""
import json, csv, os, random
import numpy as np
import torch
from seqeval.metrics import precision_score, recall_score, f1_score, classification_report

LABELS = ["B-LOC", "B-ORG", "B-PER", "I-LOC", "I-ORG", "I-PER", "O"]  # same order as Stage 1/2 models
LABEL2ID = {l: i for i, l in enumerate(LABELS)}


def _norm_tag(t):
    t = str(t).strip()
    if t in ("", "0", "O", "o"):
        return "O"
    t = t.replace("_", "-").upper()
    if t.startswith(("B-", "I-")):
        p, ty = t.split("-", 1)
        ty = {"PERSON": "PER", "LOCATION": "LOC", "ORGANIZATION": "ORG", "ORGANISATION": "ORG"}.get(ty, ty)
        return f"{p}-{ty}"
    return t


def load_ner(path):
    """Return list of dicts {words, ner, source?}. Supports JSONL/JSON (words/tokens + ner/tags/labels)
    and CoNLL-style text (token<TAB/space>tag, blank line between sentences)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        text = f.read()
    s = text.lstrip()
    if s.startswith("[") or s.startswith("{"):
        try:
            obj = json.loads(text)
            items = obj if isinstance(obj, list) else obj.get("data", [obj])
        except json.JSONDecodeError:
            items = [json.loads(l) for l in text.splitlines() if l.strip()]
        for it in items:
            w = it.get("words") or it.get("tokens")
            t = it.get("ner") or it.get("ner_tags") or it.get("tags") or it.get("labels")
            if t and isinstance(t[0], int):
                t = [LABELS[i] for i in t]
            src = it.get("source") or it.get("domain") or it.get("src")
            rows.append({"words": list(w), "ner": [_norm_tag(x) for x in t], "source": src})
    else:
        w, t = [], []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                if w:
                    rows.append({"words": w, "ner": t, "source": None}); w, t = [], []
                continue
            parts = line.split()
            w.append(parts[0]); t.append(_norm_tag(parts[-1]))
        if w:
            rows.append({"words": w, "ner": t, "source": None})
    for r in rows:
        assert len(r["words"]) == len(r["ner"]), "word/tag length mismatch"
    return rows


def tag_counts(rows):
    from collections import Counter
    c = Counter(t for r in rows for t in r["ner"])
    ents = Counter(t[2:] for r in rows for t in r["ner"] if t.startswith("B-"))
    return {"tags": {l: c.get(l, 0) for l in LABELS}, "entities": dict(ents),
            "sentences": len(rows), "sentences_with_entity": sum(any(t != "O" for t in r["ner"]) for r in rows)}


@torch.no_grad()
def predict(model, tokenizer, rows, max_length=128, batch_size=64, device="cuda"):
    """Word-level predictions (first sub-token). Words cut off by truncation are predicted 'O'
    while their gold tags are kept, so the gold entity count never shrinks."""
    model.eval().to(device)
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    preds, n_trunc = [], 0
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        enc = tokenizer([r["words"] for r in batch], is_split_into_words=True, truncation=True,
                        max_length=max_length, padding=True, return_tensors="pt")
        logits = model(**{k: v.to(device) for k, v in enc.items()}).logits.argmax(-1).cpu().numpy()
        for b, r in enumerate(batch):
            out = ["O"] * len(r["words"]); seen = set()
            for pos, wid in enumerate(enc.word_ids(batch_index=b)):
                if wid is not None and wid not in seen:
                    seen.add(wid); out[wid] = id2label[int(logits[b, pos])]
            if len(seen) < len(r["words"]):
                n_trunc += 1
            preds.append(out)
    return preds, n_trunc


def scores(gold, pred):
    rep = classification_report(gold, pred, output_dict=True, zero_division=0)
    per_type = {t: round(100 * rep[t]["f1-score"], 2) for t in ("PER", "LOC", "ORG") if t in rep}
    support = {t: int(rep[t]["support"]) for t in ("PER", "LOC", "ORG") if t in rep}
    return {"P": round(100 * precision_score(gold, pred, zero_division=0), 2),
            "R": round(100 * recall_score(gold, pred, zero_division=0), 2),
            "F1": round(100 * f1_score(gold, pred, zero_division=0), 2),
            "n_gold": sum(support.values()), "per_type_F1": per_type, "support": support}


def bootstrap_gap(gold_a, pred_a, gold_b, pred_b, n=2000, seed=42):
    """F1(a) - F1(b) with independent sentence-level bootstrap resampling of each set."""
    rng = random.Random(seed)
    diffs = []
    ia, ib = range(len(gold_a)), range(len(gold_b))
    for _ in range(n):
        sa = [rng.choice(ia) for _ in ia]; sb = [rng.choice(ib) for _ in ib]
        fa = f1_score([gold_a[i] for i in sa], [pred_a[i] for i in sa], zero_division=0)
        fb = f1_score([gold_b[i] for i in sb], [pred_b[i] for i in sb], zero_division=0)
        diffs.append(100 * (fa - fb))
    return [round(float(np.percentile(diffs, 2.5)), 2), round(float(np.percentile(diffs, 97.5)), 2)]


def bootstrap_ci(gold, pred, n=2000, seed=42):
    rng = random.Random(seed); idx = range(len(gold)); fs = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        fs.append(100 * f1_score([gold[i] for i in s], [pred[i] for i in s], zero_division=0))
    return [round(float(np.percentile(fs, 2.5)), 2), round(float(np.percentile(fs, 97.5)), 2)]


def write_predictions(path, rows, preds):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["sent_id", "source", "token", "gold", "pred"])
        for i, (r, p) in enumerate(zip(rows, preds)):
            for tok, g, q in zip(r["words"], r["ner"], p):
                w.writerow([i, r.get("source"), tok, g, q])
