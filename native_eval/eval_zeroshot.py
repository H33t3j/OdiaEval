"""Stage 3 rerun: efficient-pick Naamapadam model on Naamapadam test vs native Odia test (translationese gap)."""
import argparse, json, os
from transformers import AutoTokenizer, AutoModelForTokenClassification
from ner_common import load_ner, predict, scores, bootstrap_gap, bootstrap_ci, write_predictions, tag_counts
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--bench_test", required=True)
ap.add_argument("--native_test", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--max_length", type=int, default=128)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
tok = AutoTokenizer.from_pretrained("ai4bharat/IndicBERTv2-MLM-only")
model = AutoModelForTokenClassification.from_pretrained(a.ckpt)
res = {"checkpoint": a.ckpt, "max_length": a.max_length}
data = {"naamapadam_test": load_ner(a.bench_test), "native_test": load_ner(a.native_test)}
P = {}
for name, rows in data.items():
    p, nt = predict(model, tok, rows, a.max_length); P[name] = p
    g = [r["ner"] for r in rows]
    res[name] = scores(g, p) | {"sentences": len(rows), "truncated_sentences": nt, "F1_95CI": bootstrap_ci(g, p)}
    write_predictions(f"{a.out}/{name}_predictions.csv", rows, p)
nat = data["native_test"]
for src in sorted({r["source"] for r in nat if r["source"]}):
    idx = [i for i, r in enumerate(nat) if r["source"] == src]
    res[f"native_test[{src}]"] = scores([nat[i]["ner"] for i in idx], [P["native_test"][i] for i in idx]) | {"sentences": len(idx)}
gb, gn = [r["ner"] for r in data["naamapadam_test"]], [r["ner"] for r in nat]
f_b, f_n = res["naamapadam_test"]["F1"], res["native_test"]["F1"]
res["gap"] = {"abs_F1_points": round(f_b - f_n, 2), "relative_pct": round(100 * (f_b - f_n) / f_b, 1),
              "95CI": bootstrap_gap(gb, P["naamapadam_test"], gn, P["native_test"]),
              "per_type_drop": {t: round(res["naamapadam_test"]["per_type_F1"].get(t, 0) - res["native_test"]["per_type_F1"].get(t, 0), 2) for t in ("PER", "LOC", "ORG")}}
res["native_test_counts"] = tag_counts(nat)
json.dump(res, open(f"{a.out}/zeroshot_results.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(res, indent=2, ensure_ascii=False))
