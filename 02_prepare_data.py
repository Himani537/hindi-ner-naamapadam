"""Part 2b: leakage removal -> noise filters (every rule logged) -> sampling -> BIO->JSON -> optional Hub push.
  filtered   : python 02_prepare_data.py --n 8000 --out data --hub_repo USER/naamapadam-hi-ner-json
  unfiltered : python 02_prepare_data.py --n 8000 --out data_unfiltered --no_filter      (ablation: same size, same seed)
Validation and test files are IDENTICAL between the two runs (separate RNG), so the ablation changes only the train set."""
import argparse, json, random
from collections import Counter, defaultdict
from common import norm, loose_key, is_valid_bio, bio_to_entities, to_json, devanagari_ratio
from data_io import load_naamapadam
import unicodedata

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=8000); ap.add_argument("--n_val", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42); ap.add_argument("--neg_frac", type=float, default=0.15,
    help="share of no-entity sentences kept in the filtered train set")
ap.add_argument("--no_filter", action="store_true"); ap.add_argument("--out", default="data")
ap.add_argument("--hub_repo", default=None); ap.add_argument("--local_dir", default=None)
ap.add_argument("--min_count", type=int, default=20, help="min corpus frequency for frequency-based noise rules")
a = ap.parse_args()
rnd, val_rnd = random.Random(a.seed), random.Random(12345)    # val sample must not depend on filtering

D = load_naamapadam("hi", a.local_dir)
def prep(rows):
    return [dict(id=i, tokens=r["tokens"], tags=r["tags"], sent=" ".join(r["tokens"]),
                 key=norm(" ".join(r["tokens"])), lkey=loose_key(" ".join(r["tokens"]))) for i, r in enumerate(rows)]
train, val, test = prep(D["train"]), prep(D["validation"]), prep(D["test"])
log = dict(args=vars(a), raw=dict(train=len(train), validation=len(val), test=len(test)), rules=[])

def rule(name, rows, keep):
    before = len(rows); out = [r for r in rows if keep(r)]
    log["rules"].append(dict(rule=name, removed=before - len(out), left=len(out))); print(f"{name}: -{before - len(out)} -> {len(out)}")
    return out

# ---------- mandatory for BOTH variants: leakage + duplicates (near-duplicate key is a superset of the exact key)
test_l = {r["lkey"] for r in test}
val = rule("[val] drop rows whose sentence (exact or near-duplicate) is in TEST", val, lambda r: r["lkey"] not in test_l)
seen = set()
def first(r):
    if r["lkey"] in seen: return False
    seen.add(r["lkey"]); return True
val = rule("[val] drop near-duplicate rows inside validation", val, first)
val_l = {r["lkey"] for r in val}
train = rule("[train] drop rows in TEST (exact or near-duplicate)", train, lambda r: r["lkey"] not in test_l)
train = rule("[train] drop rows in VALIDATION (exact or near-duplicate)", train, lambda r: r["lkey"] not in val_l)
seen = set()
train = rule("[train] drop near-duplicate rows inside train (keep first)", train, first)

# ---------- noise filters (filtered variant only)
if not a.no_filter:
    def letters(t): return any(unicodedata.category(c)[0] == "L" for c in t)
    train = rule("invalid BIO (I-X without a preceding B-X/I-X of same type)", train, lambda r: is_valid_bio(r["tags"]))
    train = rule("sentence shorter than 5 or longer than 80 tokens", train, lambda r: 5 <= len(r["tokens"]) <= 80)
    train = rule("less than 60% Devanagari letters (script/alignment noise)", train, lambda r: devanagari_ratio(r["sent"]) >= 0.6)
    def degenerate(r):
        for t, _ in bio_to_entities(r["tokens"], r["tags"]):
            if not letters(t) or len(t.replace(" ", "")) < 2 or len(t.split()) > 6: return True
        return False
    train = rule("degenerate entity (no letters / 1 char / >6 tokens)", train, lambda r: not degenerate(r))

    # corpus-statistics rules, computed on the train rows that survived the rules above
    surf, o_cnt = defaultdict(Counter), Counter()
    for r in train:
        for t, ty in bio_to_entities(r["tokens"], r["tags"]): surf[t][ty] += 1
        for tok, tag in zip(r["tokens"], r["tags"]):
            if tag == "O": o_cnt[tok] += 1
    major = {s: c.most_common(1)[0] for s, c in surf.items() if sum(c.values()) >= a.min_count}
    major = {s: (ty, n / sum(surf[s].values())) for s, (ty, n) in major.items() if n / sum(surf[s].values()) >= 0.9}
    def type_flip(r):   # entity string that is ~always one type elsewhere, but labelled differently here
        return any(t in major and major[t][0] != ty for t, ty in bio_to_entities(r["tokens"], r["tags"]))
    train = rule(f"entity string (>= {a.min_count} uses, >=90% one type) labelled with a different type", train, lambda r: not type_flip(r))
    ent1 = {s for s, c in surf.items() if " " not in s and sum(c.values()) >= 30
            and sum(c.values()) / (sum(c.values()) + o_cnt[s]) >= 0.9}
    def missed(r):       # a token that is ~always an entity elsewhere but is tagged O here (projection dropped it)
        return any(tag == "O" and tok in ent1 for tok, tag in zip(r["tokens"], r["tags"]))
    train = rule("token that is an entity >=90% of the time elsewhere but tagged O here (missed entity)", train, lambda r: not missed(r))

    has = lambda r: any(t != "O" for t in r["tags"])
    pos, neg = [r for r in train if has(r)], [r for r in train if not has(r)]
    k_neg = min(len(neg), round(a.neg_frac * a.n))
    log["rules"].append(dict(rule=f"downsample no-entity sentences to {a.neg_frac:.0%} of target size", removed=len(neg) - k_neg, left=len(pos) + k_neg))
    train = rnd.sample(pos, min(len(pos), a.n - k_neg)) + rnd.sample(neg, k_neg)
else:
    train = rnd.sample(train, min(len(train), a.n))
rnd.shuffle(train)
train = train[:a.n]
log["final_train_rows"] = len(train)
log["final_train_with_entities"] = sum(any(t != "O" for t in r["tags"]) for r in train)
val_s = val_rnd.sample(val, min(a.n_val, len(val))); log["final_validation_rows"] = len(val_s)
log["final_test_rows"] = len(test)

# ---------- convert BIO -> JSON target and write
def conv(rows, keep_id=True):
    return [dict(id=r["id"], sentence=r["sent"], output=to_json(bio_to_entities(r["tokens"], r["tags"]))) for r in rows]
import os; os.makedirs(a.out, exist_ok=True)
for name, rows in [("train", train), ("validation", val_s), ("test", test)]:
    with open(f"{a.out}/{name}.jsonl", "w", encoding="utf-8") as f:
        for x in conv(rows): f.write(json.dumps(x, ensure_ascii=False) + "\n")
with open(f"{a.out}/prep_log.json", "w", encoding="utf-8") as f:
    json.dump(log, f, indent=1, ensure_ascii=False)

card = f"""---
license: cc0-1.0
language: [hi]
task_categories: [token-classification]
pretty_name: naamapadam-hi NER as JSON ({'unfiltered' if a.no_filter else 'filtered'}, {len(train)} rows)
---
# naamapadam (Hindi) - NER-as-JSON, {'UNFILTERED' if a.no_filter else 'FILTERED'} subset

Derived from `ai4bharat/naamapadam` config `hi` (machine-labelled train/validation; hand-labelled test, not included here).
Each row: `sentence` (tokens joined by a space) and `output` (target JSON `{{"entities": [{{"text":..., "type": "PER|ORG|LOC"}}]}}`).

## How it was built (seed {a.seed})
Raw rows: train {log['raw']['train']:,}, validation {log['raw']['validation']:,}, test {log['raw']['test']:,}.
Rules were applied in this order; each count is rows removed at that step.

| rule | removed | left |
|---|---|---|
""" + "\n".join(f"| {r['rule']} | {r['removed']:,} | {r['left']:,} |" for r in log["rules"]) + f"""

Final: **{len(train):,}** train rows ({log['final_train_with_entities']:,} with at least one entity), **{len(val_s):,}** validation rows
(identical for the filtered and unfiltered variants). Validation rows overlapping the test set were removed first; train rows
overlapping test or validation were removed (exact or near-duplicate match, where near-duplicate = same letters/matras ignoring
punctuation, digits, spacing and case).

## Known limitations
- Labels are machine-projected from English NER via word alignment and remain noisy; the filters are heuristic and remove
  only a fraction of the errors. Entity types can still be wrong and entities can still be missing.
- Licence: the card/metadata of the source says CC0, but the source's loading script header says CC BY-NC 4.0; check upstream before commercial use.
- `text` is the space-joined token span, so punctuation attached by tokenisation in the source stays as in the source.
"""
with open(f"{a.out}/DATASET_CARD.md", "w", encoding="utf-8") as f:
    f.write(card)
print(json.dumps({k: v for k, v in log.items() if k != "rules"}, indent=1))

if a.hub_repo:
    from datasets import Dataset, DatasetDict
    from huggingface_hub import DatasetCard
    ds = DatasetDict(train=Dataset.from_list(conv(train)), validation=Dataset.from_list(conv(val_s)))
    ds.push_to_hub(a.hub_repo)                     # test split is deliberately NOT published
    try:
        DatasetCard(card).push_to_hub(a.hub_repo)  # replaces the auto README with our card
    except Exception as e:
        print("Could not push card automatically, upload data/DATASET_CARD.md as README.md manually:", e)
