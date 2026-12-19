"""Part 2a: verify the dataset card against the data; duplicates/overlap across ALL splits; noise statistics.
Usage: python 01_inspect.py [--local_dir DIR]   -> inspection_report.json + printed samples to READ by eye."""
import argparse, json, random
from collections import Counter, defaultdict
from common import norm, loose_key, is_valid_bio, bio_to_entities, devanagari_ratio, LABELS
from data_io import load_naamapadam

ap = argparse.ArgumentParser(); ap.add_argument("--local_dir", default=None); a = ap.parse_args()
D = load_naamapadam("hi", a.local_dir)
EXPECTED = {"train": 985787, "validation": 13460, "test": 867}       # numbers given in the assessment doc
rep = {"expected_rows_from_assessment": EXPECTED, "splits": {}}

keys = {}
for sp, rows in D.items():
    ex, lo = [norm(" ".join(r["tokens"])) for r in rows], [loose_key(" ".join(r["tokens"])) for r in rows]
    keys[sp] = (ex, lo)
    ents = [e for r in rows for e in bio_to_entities(r["tokens"], r["tags"])]
    # same sentence, different annotation inside a split
    ann = defaultdict(set)
    for k, r in zip(ex, rows): ann[k].add(tuple(r["tags"]))
    rep["splits"][sp] = dict(
        rows=len(rows), rows_match_assessment=len(rows) == EXPECTED[sp],
        exact_duplicate_rows=len(ex) - len(set(ex)), near_duplicate_rows=len(lo) - len(set(lo)),
        same_sentence_conflicting_labels=sum(len(v) > 1 for v in ann.values()),
        invalid_bio_rows=sum(not is_valid_bio(r["tags"]) for r in rows),
        rows_without_entities=sum(all(t == "O" for t in r["tags"]) for r in rows),
        avg_tokens=sum(len(r["tokens"]) for r in rows) / len(rows),
        low_devanagari_rows=sum(devanagari_ratio(k) < 0.6 for k in ex),
        tags_seen=sorted({t for r in rows for t in r["tags"]}),
        tags_outside_expected_label_set=sorted({t for r in rows for t in r["tags"]} - set(LABELS)),
        entities=Counter(ty for _, ty in ents).most_common(),
        multi_token_entity_share=sum(" " in t for t, _ in ents) / max(1, len(ents)))
S = {sp: (set(v[0]), set(v[1])) for sp, v in keys.items()}
rep["overlap_exact"] = {f"{x}&{y}": len(S[x][0] & S[y][0]) for x, y in [("train", "validation"), ("train", "test"), ("validation", "test")]}
rep["overlap_near_dup"] = {f"{x}&{y}": len(S[x][1] & S[y][1]) for x, y in [("train", "validation"), ("train", "test"), ("validation", "test")]}
with open("inspection_report.json", "w", encoding="utf-8") as f:
    json.dump(rep, f, indent=1, ensure_ascii=False)
print(json.dumps(rep, indent=1, ensure_ascii=False))

# ---- noise exploration (use these to write your 'kinds of label errors' section with real examples)
tr = D["train"]; rnd = random.Random(0)
by_surface = defaultdict(Counter)
for r in tr:
    for t, ty in bio_to_entities(r["tokens"], r["tags"]): by_surface[t][ty] += 1
print("\n== most frequent entity strings with MIXED types (type-flip noise candidates)")
mixed = [(sum(c.values()), s, dict(c)) for s, c in by_surface.items() if sum(c.values()) >= 50 and len(c) > 1]
for n, s, c in sorted(mixed, reverse=True)[:25]: print(n, s, c)
print("\n== most frequent single-token ENTITY strings per type")
for ty in ("PER", "ORG", "LOC"):
    print(ty, [(s, c[ty]) for s, c in sorted(by_surface.items(), key=lambda kv: -kv[1][ty])[:15] if " " not in s])
print("\n== 40 random train rows: token/TAG (read them!)")
for i in rnd.sample(range(len(tr)), 40):
    print(i, " ".join(t if g == "O" else f"{t}/{g}" for t, g in zip(tr[i]["tokens"], tr[i]["tags"])))
print("\n== 15 random TEST rows (hand-labelled, for comparison of style; never used for training)")
te = D["test"]
for i in rnd.sample(range(len(te)), 15):
    print(i, " ".join(t if g == "O" else f"{t}/{g}" for t, g in zip(te[i]["tokens"], te[i]["tags"])))
