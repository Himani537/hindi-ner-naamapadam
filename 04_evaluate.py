"""Part 4: score raw outputs against the hand-labelled test gold; write predictions.jsonl, errors.jsonl, scores json.
  python 04_evaluate.py --raw ft_raw.jsonl --name finetuned --pred_out predictions.jsonl --errors_out errors.jsonl"""
import argparse, json
from collections import Counter
from common import parse_output, classify_errors, TYPES
from scorer import run, report

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True); ap.add_argument("--name", required=True); ap.add_argument("--test", default="data/test.jsonl")
ap.add_argument("--pred_out", default=None); ap.add_argument("--errors_out", default=None); ap.add_argument("--n_boot", type=int, default=1000)
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()
with open(a.test, encoding="utf-8") as f:
    test = [json.loads(l) for l in f if l.strip()][:a.limit]
with open(a.raw, encoding="utf-8") as f:
    raw = [json.loads(l)["raw"] for l in f if l.strip()][:a.limit]
assert len(raw) == len(test), f"{len(raw)} outputs vs {len(test)} test rows"
gold = [[(e["text"], e["type"]) for e in json.loads(r["output"])["entities"]] for r in test]

res = {}
for lenient in (False, True):
    point, ci, inv = run(raw, gold, a.n_boot, lenient=lenient)
    report(point, ci, inv, f"{a.name} [{'LENIENT (supplementary)' if lenient else 'STRICT (primary)'}]")
    res["lenient" if lenient else "strict"] = dict(point=point, ci=ci, invalid_rate=inv)
parsed = [parse_output(o) for o in raw]
n_pred = sum(len(p) for p, _ in parsed)
halluc = sum(1 for (p, _), r in zip(parsed, test) for t, _ in p if t not in r["sentence"])
res["pred_entities"] = n_pred; res["pred_text_not_in_sentence"] = halluc
res["gold_entities"] = sum(len(g) for g in gold)
print(f"predicted entities: {n_pred} (gold {res['gold_entities']}); predicted spans not found in the sentence: {halluc}")
cats = Counter(); err_rows = []
for i, ((p, ok), g, r) in enumerate(zip(parsed, gold, test)):
    errs = classify_errors(p, g)
    if not ok: cats["invalid_json_sentences"] += 1
    for k, ge, pe in errs: cats[k] += 1
    if errs or not ok: err_rows.append(dict(i=i, sentence=r["sentence"], valid_json=ok, gold=g, pred=p, errors=[dict(kind=k, gold=ge, pred=pe) for k, ge, pe in errs]))
res["auto_error_buckets"] = dict(cats); print("automatic error buckets (starting point for manual analysis):", dict(cats))
with open(f"scores_{a.name}.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
if a.pred_out:      # one line per test row, in test order, in the required output format
    with open(a.pred_out, "w", encoding="utf-8") as f:
        for p, _ in parsed: f.write(json.dumps({"entities": [{"text": t, "type": ty} for t, ty in p]}, ensure_ascii=False) + "\n")
if a.errors_out:
    with open(a.errors_out, "w", encoding="utf-8") as f:
        for e in err_rows: f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"{len(err_rows)} sentences with errors -> {a.errors_out}")
