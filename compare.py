"""Is the gain bigger than the noise? Paired bootstrap on overall F1 (same resampled test sentences for both systems).
  python compare.py --raw_a base_raw.jsonl --raw_b ft_raw.jsonl"""
import argparse, json
from common import parse_output, paired_bootstrap
ap = argparse.ArgumentParser(); ap.add_argument("--raw_a", required=True); ap.add_argument("--raw_b", required=True)
ap.add_argument("--test", default="data/test.jsonl"); ap.add_argument("--n_boot", type=int, default=2000); a = ap.parse_args()
test = [json.loads(l) for l in open(a.test, encoding="utf-8")]
gold = [[(e["text"], e["type"]) for e in json.loads(r["output"])["entities"]] for r in test]
load = lambda p: [parse_output(json.loads(l)["raw"])[0] for l in open(p, encoding="utf-8")]
d, (lo, hi), p = paired_bootstrap(load(a.raw_a), load(a.raw_b), gold, a.n_boot)
print(f"overall F1 difference (B - A) = {d:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  share of resamples with diff<=0: {p:.4f}")
print("gain is larger than sampling noise" if lo > 0 else "gain is NOT clearly larger than sampling noise")
