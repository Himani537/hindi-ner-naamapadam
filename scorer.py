"""Standalone scorer. Usage: python scorer.py predictions.jsonl gold.jsonl [--lenient]
Both files: one {"entities": [{"text":..., "type":...}]} per line, same order."""
import sys, json
from common import parse_output, score, TYPES, strict_key, lenient_key

def run(raw_outputs, golds, n_boot=1000, lenient=False):
    parsed = [parse_output(o) for o in raw_outputs]
    point, ci = score([p for p, _ in parsed], golds, n_boot, key=lenient_key if lenient else strict_key)
    return point, ci, sum(1 for _, ok in parsed if not ok) / len(parsed)

def report(point, ci, invalid_rate, name=""):
    print(f"== {name} | invalid JSON: {invalid_rate:.1%} (scored as an empty prediction -> all its gold entities are FN)")
    for k in TYPES + ["overall"]:
        p, r, f = point[k]
        print(f"{k:8s} P={p:.3f} R={r:.3f} F1={f:.3f}   F1 95% CI [{ci[k][0]:.3f}, {ci[k][1]:.3f}]")

def _load_entities(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            x = json.loads(l)
            if "entities" in x:
                rows.append([(e["text"], e["type"]) for e in x["entities"]])
            elif "output" in x:
                obj = json.loads(x["output"]) if isinstance(x["output"], str) else x["output"]
                rows.append([(e["text"], e["type"]) for e in obj["entities"]])
            else:
                raise KeyError(f"Expected 'entities' or 'output' key in {path}")
    return rows

if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        raw = [json.dumps(json.loads(l), ensure_ascii=False) for l in f if l.strip()]
    gold = _load_entities(sys.argv[2])
    report(*run(raw, gold, lenient="--lenient" in sys.argv), name=sys.argv[1])
