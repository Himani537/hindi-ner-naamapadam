"""Load naamapadam WITHOUT the (now unsupported) dataset loading script.
The repo's naamapadam.py only downloads data/{lang}_IndicNER_v1.0.zip and renames words->tokens, ner->ner_tags."""
import json, os, zipfile
from common import LABELS

REPO, VERSION = "ai4bharat/naamapadam", "1.0"

def _read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            toks = r["words"] if "words" in r else r["tokens"]
            tags = r["ner"] if "ner" in r else r["ner_tags"]
            tags = [LABELS[t] if isinstance(t, int) else t for t in tags]
            assert len(toks) == len(tags), "token/tag length mismatch"
            rows.append(dict(tokens=toks, tags=tags))
    return rows

def _find(root):
    found = {}
    for d, _, files in os.walk(root):
        for fn in files:
            low = fn.lower()
            if not low.endswith(".json"): continue
            sp = "train" if "train" in low else "test" if "test" in low else "validation" if ("val" in low or "dev" in low) else None
            if sp: found.setdefault(sp, []).append(os.path.join(d, fn))
    for sp in ("train", "validation", "test"):
        if len(found.get(sp, [])) != 1: raise FileNotFoundError(f"expected exactly one {sp} file under {root}, got {found.get(sp)}")
    return {k: v[0] for k, v in found.items()}

def load_naamapadam(lang="hi", local_dir=None, cache_dir="naamapadam_raw"):
    """Returns {'train': [...], 'validation': [...], 'test': [...]} with rows {'tokens': [...], 'tags': ['B-PER', ...]}.
    local_dir: a directory that already holds the extracted *_train/_val/_test.json files (used by tests)."""
    if local_dir is None:
        from huggingface_hub import hf_hub_download
        z = hf_hub_download(REPO, f"data/{lang}_IndicNER_v{VERSION}.zip", repo_type="dataset")
        local_dir = os.path.join(cache_dir, lang)
        if not os.path.isdir(local_dir):
            with zipfile.ZipFile(z) as zf: zf.extractall(local_dir)
    return {sp: _read_jsonl(p) for sp, p in _find(local_dir).items()}
