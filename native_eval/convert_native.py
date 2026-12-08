"""Convert native Odia NER (raw text + char-span entities) to word-level BIO, Naamapadam-style tokens.
Tokens: maximal runs of non-space, non-punctuation/symbol chars; each punctuation/symbol char is its own token
(matches Naamapadam, where ',' and '।' are separate words). A token gets an entity tag if it overlaps the span.
Overlapping/nested spans: keep the longer span, drop the other (counted in the report)."""
import json, sys, unicodedata
from collections import Counter

def is_punct(ch):
    return unicodedata.category(ch)[0] in "PS"

def tokenize(text):
    toks, i, n = [], 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace() or unicodedata.category(ch) in ("Cf", "Cc") and ch not in "‌‍":
            i += 1; continue
        if is_punct(ch):
            toks.append((ch, i, i + 1)); i += 1; continue
        j = i
        while j < n and not text[j].isspace() and not is_punct(text[j]) and unicodedata.category(text[j]) != "Cc":
            j += 1
        toks.append((text[i:j], i, j)); i = j
    return toks

def convert(path):
    rows, stats = [], Counter()
    for line in open(path, encoding="utf-8"):
        if not line.strip(): continue
        r = json.loads(line)
        toks = tokenize(r["text"])
        tags = ["O"] * len(toks)
        spans = sorted(r["entities"], key=lambda e: -(e["end"] - e["start"]))
        for e in spans:
            idx = [k for k, (_, s, t) in enumerate(toks) if s < e["end"] and t > e["start"]]
            stats["spans_in"] += 1
            if not idx: stats["dropped_no_token"] += 1; continue
            if any(tags[k] != "O" for k in idx): stats["dropped_overlap"] += 1; continue
            for m, k in enumerate(idx): tags[k] = ("B-" if m == 0 else "I-") + e["label"]
            stats["spans_kept"] += 1
        rows.append({"id": r["id"], "source": r["source"], "words": [t for t, _, _ in toks], "ner": tags})
    return rows, stats

if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    rows, st = convert(src)
    with open(dst, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ents = Counter((r["source"], t[2:]) for r in rows for t in r["ner"] if t.startswith("B-"))
    print(dst, len(rows), "sentences;", dict(st), "; empty:", sum(not r["words"] for r in rows))
    print("  entities by source/type:", dict(sorted(ents.items())))
