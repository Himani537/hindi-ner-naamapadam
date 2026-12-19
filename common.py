"""Shared helpers: BIO<->JSON, prompt, output parsing, scoring. Pure Python (no torch), unit-tested in tests/."""
import json, re, unicodedata, random
from collections import Counter

TYPES = ["PER", "ORG", "LOC"]
LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]   # naamapadam ClassLabel order (from its loading script)
INSTRUCTION = ("Extract named entities (PER = person, ORG = organisation, LOC = location) from the Hindi sentence. "
               'Return only JSON: {"entities": [{"text": "...", "type": "PER|ORG|LOC"}]}. '
               'Entity text must be copied exactly from the sentence. If there are none, return {"entities": []}.')

# ---------------------------------------------------------------- text normalisation
def norm(s):
    """NFC + collapse whitespace. This is the ONLY normalisation used by the strict scorer."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()

def loose_key(s):
    """Near-duplicate key: keep only letters + combining marks (Devanagari matras are category M, so they must be kept)."""
    return "".join(c for c in unicodedata.normalize("NFC", s) if unicodedata.category(c)[0] in "LM").lower()

def lenient_text(s):
    """Used only for the *supplementary* lenient score: drop ZWJ/ZWNJ, strip edge punctuation."""
    s = norm(s.replace("\u200d", "").replace("\u200c", ""))
    while s and unicodedata.category(s[0])[0] == "P": s = s[1:]
    while s and unicodedata.category(s[-1])[0] == "P": s = s[:-1]
    return s.strip()

def devanagari_ratio(s):
    chars = [c for c in s if unicodedata.category(c)[0] in "LM"]
    return sum("\u0900" <= c <= "\u097f" for c in chars) / len(chars) if chars else 0.0

# ---------------------------------------------------------------- BIO <-> JSON
def bio_to_entities(tokens, tags):
    """tags: strings like 'B-PER'. I-X after O or after a different type starts a new entity (lenient reading)."""
    ents, cur, cur_t = [], [], None
    for tok, tag in zip(tokens, tags):
        if tag == "O":
            if cur: ents.append((" ".join(cur), cur_t)); cur, cur_t = [], None
            continue
        p, t = tag.split("-", 1)
        if p == "B" or cur_t != t:
            if cur: ents.append((" ".join(cur), cur_t))
            cur, cur_t = [tok], t
        else:
            cur.append(tok)
    if cur: ents.append((" ".join(cur), cur_t))
    return ents

def is_valid_bio(tags):
    prev = "O"
    for tag in tags:
        if tag.startswith("I-") and (prev == "O" or prev[2:] != tag[2:]): return False
        prev = tag
    return True

def to_json(ents):
    return json.dumps({"entities": [{"text": t, "type": ty} for t, ty in ents]}, ensure_ascii=False)

def build_prompt(sentence, shots=()):
    s = INSTRUCTION + "\n\n"
    for sent, out in shots:
        s += f"Sentence: {sent}\nJSON: {out}\n\n"
    return s + f"Sentence: {sentence}\nJSON:"

# ---------------------------------------------------------------- parsing model output
def parse_output(text):
    """Return (entities, valid). Finds the FIRST JSON object containing an 'entities' key (so a base model that keeps
    rambling or repeats the few-shot pattern is not penalised for text after its first answer).
    Schema-invalid or unparseable -> ([], False)."""
    dec, i = json.JSONDecoder(), text.find("{")
    while i != -1:
        try:
            obj, _ = dec.raw_decode(text[i:])
        except ValueError:
            i = text.find("{", i + 1); continue
        if isinstance(obj, dict) and "entities" in obj:
            ents = obj["entities"]
            if not isinstance(ents, list): return [], False
            out = []
            for e in ents:
                if (not isinstance(e, dict) or e.get("type") not in TYPES
                        or not isinstance(e.get("text"), str) or not e["text"].strip()):
                    return [], False
                out.append((e["text"], e["type"]))
            return out, True
        i = text.find("{", i + 1)
    return [], False

# ---------------------------------------------------------------- scoring
def strict_key(e): return (norm(e[0]), e[1])
def lenient_key(e): return (lenient_text(e[0]), e[1])

def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

def counts_per_sentence(pred, gold, key=strict_key):
    """Entity-level matching: a predicted entity is a TP iff (normalised text, type) equals a gold entity.
    Duplicates: multiset matching - an entity mentioned twice must be predicted twice."""
    out = {}
    for t in TYPES:
        P = Counter(key(e) for e in pred if e[1] == t)
        G = Counter(key(e) for e in gold if e[1] == t)
        tp = sum((P & G).values())
        out[t] = (tp, sum(P.values()) - tp, sum(G.values()) - tp)
    return out

def aggregate(per_sent):
    res, tot = {}, [0, 0, 0]
    for t in TYPES:
        c = [sum(s[t][i] for s in per_sent) for i in range(3)]
        res[t] = prf(*c); tot = [a + b for a, b in zip(tot, c)]
    res["overall"] = prf(*tot)          # micro-average over all entities
    return res

def score(preds, golds, n_boot=1000, seed=0, key=strict_key):
    """Point estimate + 95% percentile bootstrap CI of F1 (resampling test sentences)."""
    per = [counts_per_sentence(p, g, key) for p, g in zip(preds, golds)]
    point, rng = aggregate(per), random.Random(seed)
    boots = {k: [] for k in point}
    n = len(per)
    for _ in range(n_boot):
        a = aggregate([per[rng.randrange(n)] for _ in range(n)])
        for k in a: boots[k].append(a[k][2])
    lo, hi = int(0.025 * n_boot), int(0.975 * n_boot) - 1
    return point, {k: (sorted(v)[lo], sorted(v)[hi]) for k, v in boots.items()}

def paired_bootstrap(preds_a, preds_b, golds, n_boot=2000, seed=0, key=strict_key):
    """Paired bootstrap of overall-F1(b) - overall-F1(a) over the SAME resampled sentences."""
    pa = [counts_per_sentence(p, g, key) for p, g in zip(preds_a, golds)]
    pb = [counts_per_sentence(p, g, key) for p, g in zip(preds_b, golds)]
    rng, n, diffs = random.Random(seed), len(golds), []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(aggregate([pb[i] for i in idx])["overall"][2] - aggregate([pa[i] for i in idx])["overall"][2])
    diffs.sort()
    point = aggregate(pb)["overall"][2] - aggregate(pa)["overall"][2]
    return point, (diffs[int(.025 * n_boot)], diffs[int(.975 * n_boot) - 1]), sum(d <= 0 for d in diffs) / n_boot

def classify_errors(pred, gold):
    """Rough automatic bucketing to speed up (not replace) manual error analysis. Returns list of (kind, gold, pred)."""
    P, G = Counter(strict_key(e) for e in pred), Counter(strict_key(e) for e in gold)
    fp, fn = list((P - G).elements()), list((G - P).elements())
    out = []
    for g in fn:
        hit = None
        for p in fp:
            if p[0] == g[0] and p[1] != g[1]: hit, kind = p, "type_error"; break
        if not hit:
            for p in fp:
                if p[1] == g[1] and (p[0] in g[0] or g[0] in p[0]): hit, kind = p, "boundary_error"; break
        if not hit:
            for p in fp:
                if p[0] in g[0] or g[0] in p[0]: hit, kind = p, "boundary_and_type_error"; break
        if hit: fp.remove(hit); out.append((kind, g, hit))
        else: out.append(("missed_entity", g, None))
    out += [("spurious_entity", None, p) for p in fp]
    return out
