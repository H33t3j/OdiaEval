#!/usr/bin/env python3
"""
RESULT
=== Entity-level F1 (seqeval), same model ===
set                         P      R     F1   #gold
Naamapadam test         44.32  34.56  38.83   926
Native test (ours)      25.93   6.65  10.59   526
  native/indiccorp_v2    32.32   6.68  11.07   479
  native/youtube          8.33   6.38   7.23   47

Per type F1 (Naamapadam -> native):
  PER: 39.41 -> 1.55
  LOC: 50.21 -> 21.55
  ORG: 22.03 -> 9.36

TRANSLATIONESE GAP = +28.24 F1 points (72.7% relative), 95% CI [+20.65, +35.23]

Verifying benchmark results and summarizing the performance gap.
The model scores 38.83 F1 on Naamapadam test but only 10.59 on the native test set, a translationese gap of 28.24 F1 points (72.7% relative, 95% CI 20.65 to 35.23). The drop is mostly recall (6.65 on native) and person names (PER F1 39.41 → 1.55).
"""
import argparse
import json
import unicodedata
from collections import Counter

import numpy as np

TYPES = ["PER", "LOC", "ORG"]
INTERIOR_SPLIT = set(',;:!?()"\u201c\u201d\u2018\u2019|')


# ----------------------------------------------------------------------------
# 1. Native data: char-span JSONL  ->  word-level BIO (Naamapadam format)
# ----------------------------------------------------------------------------
def is_punct(ch):
    # Punctuation or symbol (danda, '.', ',', emoji, ...). Odia vowel signs and
    # the virama are combining marks (Mn/Mc), so they are NOT treated as punct.
    return unicodedata.category(ch)[0] in "PS"


def tokenize(text):
    """Whitespace split, then peel punctuation/emoji off word edges.
    Returns [(word, start, end)] with code-point offsets. Punctuation becomes
    its own token (Naamapadam keeps '।' as a separate token)."""
    toks, n, i = [], len(text), 0
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        j = i
        while j < n and not text[j].isspace():
            j += 1
        s, e = i, j
        while s < e and is_punct(text[s]):
            toks.append((text[s], s, s + 1))
            s += 1
        trailing = []
        while e > s and is_punct(text[e - 1]):
            trailing.append((text[e - 1], e - 1, e))
            e -= 1
        k = s
        for m in range(s, e + 1):
            if m < e and text[m] == "," and m > s and m + 1 < e \
                    and text[m - 1].isdigit() and text[m + 1].isdigit():
                continue  # keep digit-group commas: ୯,୩୪୦
            if m == e or text[m] in INTERIOR_SPLIT:
                if m > k:
                    toks.append((text[k:m], k, m))
                if m < e:
                    toks.append((text[m], m, m + 1))
                k = m + 1
        toks.extend(reversed(trailing))
        i = j
    return toks


def utf16_to_cp(text):
    """The annotation tool is a browser app, so start/end are UTF-16 code-unit
    offsets. Python indexes by code point; they differ after any emoji."""
    m = []
    for cp_i, ch in enumerate(text):
        m.append(cp_i)
        if ord(ch) > 0xFFFF:
            m.append(cp_i)
    m.append(len(text))
    return m


def to_bio(row, stats):
    text = row["text"]
    words = tokenize(text)
    tags = ["O"] * len(words)
    cmap = utf16_to_cp(text)
    spans = []
    for e in row["entities"]:
        s, en = cmap[e["start"]], cmap[e["end"]]
        while s < en and (text[s].isspace() or is_punct(text[s])):
            s += 1
        while en > s and (text[en - 1].isspace() or is_punct(text[en - 1])):
            en -= 1
        if s >= en:
            stats["empty_span"] += 1
            continue
        spans.append((s, en, e["label"]))
        stats["gold_spans"] += 1
    # longest span first, so a nested span (LOC inside "ORG: <LOC> government")
    # is dropped rather than overwriting the outer one (flat BIO can't nest).
    for s, en, lab in sorted(spans, key=lambda x: -(x[1] - x[0])):
        idx = [k for k, (_, ws, we) in enumerate(words) if ws < en and we > s]
        if not idx:
            stats["no_word_overlap"] += 1
            continue
        if any(tags[k] != "O" for k in idx):
            stats["dropped_nested_or_overlap"] += 1
            continue
        if words[idx[0]][1] < s or words[idx[-1]][2] > en:
            stats["span_cuts_inside_word"] += 1  # word-level label still assigned
        tags[idx[0]] = "B-" + lab
        for k in idx[1:]:
            tags[k] = "I-" + lab
        stats["kept_spans"] += 1
    return [w for w, _, _ in words], tags


def load_native(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    stats, out = Counter(), []
    for r in rows:
        words, tags = to_bio(r, stats)
        out.append({"id": r["id"], "source": r["source"], "words": words, "ner": tags})
    return out, stats


def load_naamapadam(path):
    out = []
    for l in open(path, encoding="utf-8"):
        l = l.strip()
        if l:
            d = json.loads(l)
            out.append({"words": d["words"], "ner": d["ner"]})
    return out


# ----------------------------------------------------------------------------
# 2. Prediction (first sub-token of each word, exactly as in training)
# ----------------------------------------------------------------------------
def predict(model, tokenizer, sents, device, bs=32, max_length=256):
    import torch

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    model.eval()
    preds = []
    for i in range(0, len(sents), bs):
        batch = sents[i : i + bs]
        enc = tokenizer(batch, is_split_into_words=True, truncation=True,
                        max_length=max_length, padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
        arg = logits.argmax(-1).cpu().numpy()
        for b in range(len(batch)):
            tags, prev = ["O"] * len(batch[b]), None
            for t, w in enumerate(enc.word_ids(batch_index=b)):
                if w is not None and w != prev:
                    tags[w] = id2label[int(arg[b, t])]
                prev = w
            preds.append(tags)
    return preds


# ----------------------------------------------------------------------------
# 3. Metrics: seqeval-style entity F1, kept as per-sentence counts so that the
#    bootstrap is just resampling rows.
# ----------------------------------------------------------------------------
def sentence_counts(gold, pred):
    """-> array [n_sent, 3 types, 3] with (true positives, n_pred, n_gold)."""
    from seqeval.metrics.sequence_labeling import get_entities

    c = np.zeros((len(gold), len(TYPES), 3), dtype=np.int64)
    for i, (g, p) in enumerate(zip(gold, pred)):
        G, P = set(get_entities(g)), set(get_entities(p))
        for t, ty in enumerate(TYPES):
            Gt = {e for e in G if e[0] == ty}
            Pt = {e for e in P if e[0] == ty}
            c[i, t] = (len(Gt & Pt), len(Pt), len(Gt))
    return c


def prf(tp, npred, ngold):
    p = tp / npred if npred else 0.0
    r = tp / ngold if ngold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return 100 * p, 100 * r, 100 * f


def summarize(c):
    tot = c.sum(axis=(0, 1))
    res = {"overall": dict(zip("PRF", prf(*tot)), n_gold=int(tot[2]), n_pred=int(tot[1]))}
    for t, ty in enumerate(TYPES):
        x = c[:, t].sum(axis=0)
        res[ty] = dict(zip("PRF", prf(*x)), n_gold=int(x[2]), n_pred=int(x[1]))
    return res


def micro_f1(c):
    return prf(*c.sum(axis=(0, 1)))[2]


def bootstrap_gap(cA, cB, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    fa, fb = [], []
    for _ in range(n_boot):
        fa.append(micro_f1(cA[rng.integers(0, len(cA), len(cA))]))
        fb.append(micro_f1(cB[rng.integers(0, len(cB), len(cB))]))
    fa, fb = np.array(fa), np.array(fb)
    ci = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    return {"naamapadam_ci95": ci(fa), "native_ci95": ci(fb), "gap_ci95": ci(fa - fb)}


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="odia_ner_model/checkpoint-61500",
                    help="fine-tuned checkpoint dir (epoch 5 = best val F1 in the notebook)")
    ap.add_argument("--naamapadam_test", default="naamapadam_odia/or_test.json")
    ap.add_argument("--native", default="02_ner_groups_2_5.jsonl")
    ap.add_argument("--out_prefix", default="translationese_gap")
    ap.add_argument("--convert_only", action="store_true")
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    native, stats = load_native(args.native)
    with open("native_test_bio.jsonl", "w", encoding="utf-8") as f:
        for r in native:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"native set: {len(native)} sentences -> native_test_bio.jsonl")
    print("conversion stats:", dict(stats))
    if args.convert_only:
        return

    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(args.model).to(device)
    run(model, tok, load_naamapadam(args.naamapadam_test), native, stats,
        args.out_prefix, args.n_boot, args.model)


def run(model, tok, naam, native, stats=None, out_prefix="translationese_gap",
        n_boot=2000, model_name="in-memory model"):
    """naam / native: lists of {"words": [...], "ner": [...]} (native also has
    "id","source"). In the notebook call:  run(model, tokenizer, test_data, native)"""
    import torch

    device = next(model.parameters()).device
    pred_naam = predict(model, tok, [r["words"] for r in naam], device)
    pred_nat = predict(model, tok, [r["words"] for r in native], device)

    cA = sentence_counts([r["ner"] for r in naam], pred_naam)
    cB = sentence_counts([r["ner"] for r in native], pred_nat)
    sA, sB = summarize(cA), summarize(cB)
    boot = bootstrap_gap(cA, cB, n_boot)

    by_source = {}
    for src in sorted({r["source"] for r in native}):
        idx = [i for i, r in enumerate(native) if r["source"] == src]
        by_source[src] = dict(n_sentences=len(idx), **summarize(cB[idx])["overall"])

    gap = sA["overall"]["F"] - sB["overall"]["F"]
    result = {
        "model": model_name,
        "naamapadam_test": sA, "native_test": sB, "native_by_source": by_source,
        "translationese_gap_F1_points": gap,
        "translationese_gap_relative_pct": 100 * gap / sA["overall"]["F"],
        "bootstrap": boot, "conversion_stats": dict(stats or {}),
        "n_sentences": {"naamapadam": len(naam), "native": len(native)},
    }
    json.dump(result, open(out_prefix + ".json", "w"), indent=2)

    with open("native_predictions.jsonl", "w", encoding="utf-8") as f:
        for r, p in zip(native, pred_nat):
            f.write(json.dumps({**r, "pred": p}, ensure_ascii=False) + "\n")

    print("\n=== Entity-level F1 (seqeval), same model ===")
    print(f"{'set':<22}{'P':>7}{'R':>7}{'F1':>7}   #gold")
    for name, s_ in (("Naamapadam test", sA), ("Native test (ours)", sB)):
        o = s_["overall"]
        print(f"{name:<22}{o['P']:7.2f}{o['R']:7.2f}{o['F']:7.2f}   {o['n_gold']}")
    for src, o in by_source.items():
        print(f"  native/{src:<14}{o['P']:7.2f}{o['R']:7.2f}{o['F']:7.2f}   {o['n_gold']}")
    print("\nPer type F1 (Naamapadam -> native):")
    for ty in TYPES:
        print(f"  {ty}: {sA[ty]['F']:.2f} -> {sB[ty]['F']:.2f}")
    lo, hi = boot["gap_ci95"]
    print(f"\nTRANSLATIONESE GAP = {gap:+.2f} F1 points "
          f"({result['translationese_gap_relative_pct']:.1f}% relative), 95% CI [{lo:+.2f}, {hi:+.2f}]")
    print("Sanity check: Naamapadam F1 should be ~39.00 (notebook cell 19).")
    return result


if __name__ == "__main__":
    main()
