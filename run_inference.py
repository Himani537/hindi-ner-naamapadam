"""Generate raw model outputs for a split (greedy decoding).
  baseline  : python run_inference.py --model M --mode fewshot --out base_raw.jsonl     (prompt tuning: use --split_file data/validation.jsonl)
  fine-tuned: python run_inference.py --model M --mode sft --adapter runs/filtered/best --out ft_raw.jsonl"""
import argparse, json, random, time, torch
from transformers import AutoTokenizer
from common import build_prompt
from modeling import load_lm, pick_dtype

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--adapter", default=None)
ap.add_argument("--mode", choices=["zeroshot", "fewshot", "sft"], required=True)
ap.add_argument("--split_file", default="data/test.jsonl"); ap.add_argument("--shots_file", default="data/validation.jsonl")
ap.add_argument("--n_shots", type=int, default=5); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--max_new_tokens", type=int, default=256); ap.add_argument("--dtype", default="auto", help="auto|fp32|fp16|bf16")
ap.add_argument("--limit", type=int, default=None); ap.add_argument("--out", required=True)
a = ap.parse_args()
cuda = torch.cuda.is_available(); dev = "cuda" if cuda else "cpu"

tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = load_lm(a.model, pick_dtype(a.dtype))
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
model.to(dev).eval()

data = [json.loads(l) for l in open(a.split_file, encoding="utf-8")][:a.limit]
shots = []
if a.mode == "fewshot":      # fixed shots drawn from VALIDATION (never test), reproducible
    pool = [json.loads(l) for l in open(a.shots_file, encoding="utf-8")]
    pos = [r for r in pool if '"entities": []' not in r["output"]]; neg = [r for r in pool if '"entities": []' in r["output"]]
    rs = random.Random(0)
    n_neg = 1 if (neg and a.n_shots > 1) else 0
    chosen = rs.sample(pos, min(len(pos), a.n_shots - n_neg)) + rs.sample(neg, n_neg)
    rs.shuffle(chosen)
    shots = [(r["sentence"], r["output"]) for r in chosen]
def render(s):
    p = build_prompt(s, shots)
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    return p + "\n"
texts = [render(r["sentence"]) for r in data]
n_tok = [len(tok(r["sentence"], add_special_tokens=False).input_ids) for r in data]

order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))        # length-sorted batches = less padding, same results
gen_kw = dict(max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
if a.mode == "fewshot": gen_kw.update(stop_strings=["\n\nSentence:"], tokenizer=tok)
def generate(batch_texts):
    enc = tok(batch_texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    with torch.no_grad(): g = model.generate(**enc, **gen_kw)
    return tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
generate(texts[:1])                                                    # warm-up, not timed
if cuda: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
outs, t0 = [None] * len(texts), time.time()
for i in range(0, len(order), a.bs):
    idx = order[i:i + a.bs]
    for j, o in zip(idx, generate([texts[j] for j in idx])): outs[j] = o
if cuda: torch.cuda.synchronize()
el = time.time() - t0
with open(a.out, "w", encoding="utf-8") as f:
    for o in outs: f.write(json.dumps({"raw": o}, ensure_ascii=False) + "\n")
cost = dict(rows=len(data), inference_seconds=el, seconds_per_sentence=el / len(data), avg_tokens_per_sentence=sum(n_tok) / len(n_tok),
            batch_size=a.bs, dtype=str(next(model.parameters()).dtype), device=torch.cuda.get_device_name(0) if cuda else "cpu",
            peak_gpu_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if cuda else None)
with open(a.out + ".cost.json", "w", encoding="utf-8") as f:
    json.dump(cost, f, indent=1, ensure_ascii=False)
print(cost)
