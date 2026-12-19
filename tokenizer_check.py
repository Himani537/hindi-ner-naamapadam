"""Evidence for the model-choice paragraph: how efficiently does each candidate's tokenizer encode Hindi?
  python tokenizer_check.py --models google/gemma-3-1b-it Qwen/Qwen2.5-1.5B-Instruct meta-llama/Llama-3.2-1B-Instruct
Uses VALIDATION sentences only. Gated models need `huggingface-cli login` + accepted terms."""
import argparse, json
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--file", default="data/validation.jsonl"); ap.add_argument("--n", type=int, default=1000); a = ap.parse_args()
sents = [json.loads(l)["sentence"] for l in open(a.file, encoding="utf-8")][:a.n]
words, chars = sum(len(s.split()) for s in sents), sum(len(s) for s in sents)
res = {}
for m in a.models:
    try:
        t = AutoTokenizer.from_pretrained(m); n = sum(len(t(s, add_special_tokens=False).input_ids) for s in sents)
        res[m] = dict(vocab_size=len(t), tokens_per_sentence=n / len(sents), tokens_per_word=n / words, chars_per_token=chars / n)
    except Exception as e:
        res[m] = dict(error=str(e)[:200])
    print(m, res[m])
with open("tokenizer_check.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
