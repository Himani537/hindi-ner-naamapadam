"""Part 3: LoRA / QLoRA fine-tuning with the plain HF Trainer. Loss is computed ONLY on the JSON answer (prompt masked).
The test split is never read here. Checkpoint = lowest VALIDATION loss.
  python 03_train.py --model Qwen/Qwen2.5-1.5B-Instruct --data data --out runs/filtered --seed 42 [--qlora] [--hub_id USER/repo]"""
import argparse, json, time, inspect, torch
from datasets import load_dataset
from transformers import AutoTokenizer, Trainer, TrainingArguments, DataCollatorForSeq2Seq, set_seed
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from common import build_prompt
from modeling import load_lm

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--data", default="data"); ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=42); ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--r", type=int, default=16)
ap.add_argument("--lora_dropout", type=float, default=0.05); ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--ga", type=int, default=4); ap.add_argument("--max_len", type=int, default=768)
ap.add_argument("--eval_steps", type=int, default=50); ap.add_argument("--max_steps", type=int, default=-1)
ap.add_argument("--qlora", action="store_true"); ap.add_argument("--no_gc", action="store_true")
ap.add_argument("--hub_id", default=None); ap.add_argument("--resume", action="store_true")
a = ap.parse_args()
set_seed(a.seed)

cuda = torch.cuda.is_available()
bf16 = cuda and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()      # T4: False -> fp32 master weights + fp16 autocast
fp16 = cuda and not bf16
base_dtype = torch.float16 if a.qlora else (torch.bfloat16 if bf16 else torch.float32)

tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None: tok.pad_token = tok.eos_token
tok.padding_side = "right"
model = load_lm(a.model, base_dtype, quant4=a.qlora)
if a.qlora: model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not a.no_gc)
model.config.use_cache = False
lcfg = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=a.lora_dropout, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lcfg); model.print_trainable_parameters()
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad); n_all = sum(p.numel() for p in model.parameters())

def encode(ex):
    prompt = build_prompt(ex["sentence"])
    if getattr(tok, "chat_template", None):
        p = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    else:
        p = prompt + "\n"
    pi = tok(p, add_special_tokens=False).input_ids
    ai = tok(ex["output"] + tok.eos_token, add_special_tokens=False).input_ids
    return dict(input_ids=pi + ai, attention_mask=[1] * (len(pi) + len(ai)), labels=[-100] * len(pi) + ai)

d = load_dataset("json", data_files={"train": f"{a.data}/train.jsonl", "validation": f"{a.data}/validation.jsonl"})
d = d.map(encode, remove_columns=d["train"].column_names)
n0 = {k: len(v) for k, v in d.items()}
d = d.filter(lambda e: len(e["input_ids"]) <= a.max_len)           # drop (never truncate: a cut JSON target teaches broken JSON)
dropped = {k: n0[k] - len(d[k]) for k in d}; print("dropped for length >", a.max_len, dropped)
lens = sorted(len(x) for x in d["train"]["input_ids"]); print("train seq len median/p95/max:", lens[len(lens)//2], lens[int(.95*len(lens))], lens[-1])

kw = dict(output_dir=a.out, num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr, per_device_train_batch_size=a.bs,
    per_device_eval_batch_size=a.bs, gradient_accumulation_steps=a.ga, warmup_ratio=0.05, lr_scheduler_type="cosine",
    bf16=bf16, fp16=fp16, logging_steps=10, eval_strategy="steps", eval_steps=a.eval_steps, save_strategy="steps",
    save_steps=a.eval_steps, save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
    greater_is_better=False,                                   # checkpoint selection = validation loss only
    seed=a.seed, report_to="none", gradient_checkpointing=cuda and not a.no_gc, use_cpu=not cuda)
if kw["gradient_checkpointing"]: kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
if a.hub_id: kw.update(push_to_hub=True, hub_model_id=a.hub_id, hub_strategy="every_save")   # survive Colab disconnects
P = inspect.signature(TrainingArguments).parameters
if "warmup_ratio" not in P: kw["warmup_steps"] = kw.pop("warmup_ratio")          # transformers>=5: float<1 means ratio
if "eval_strategy" not in P: kw["evaluation_strategy"] = kw.pop("eval_strategy")
if "use_cpu" not in P: kw["no_cuda"] = kw.pop("use_cpu")
if kw["gradient_checkpointing"]: model.enable_input_require_grads()

tr = Trainer(model=model, args=TrainingArguments(**kw), train_dataset=d["train"], eval_dataset=d["validation"],
             data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
t0 = time.time(); tr.train(resume_from_checkpoint=True if a.resume else None); secs = time.time() - t0
tr.save_model(a.out + "/best"); tok.save_pretrained(a.out + "/best")
final_eval = tr.evaluate()
info = dict(args=vars(a), lora=dict(r=a.r, alpha=2 * a.r, dropout=a.lora_dropout, targets=sorted(lcfg.target_modules)),
    trainable_params=n_train, total_params=n_all, gpu=torch.cuda.get_device_name(0) if cuda else "cpu",
    gpu_mem_gb=torch.cuda.get_device_properties(0).total_memory / 1e9 if cuda else None,
    precision="bf16" if bf16 else ("fp16-autocast+fp32-weights" if fp16 else "fp32"), qlora=a.qlora,
    train_rows=len(d["train"]), val_rows=len(d["validation"]), dropped_for_length=dropped, train_wall_seconds=secs,
    best_checkpoint=tr.state.best_model_checkpoint, best_eval_loss=tr.state.best_metric, final_eval=final_eval,
    log_history=tr.state.log_history)
with open(a.out + "/train_info.json", "w", encoding="utf-8") as f:
    json.dump(info, f, indent=1, ensure_ascii=False)
print(f"done in {secs/60:.1f} min | best val loss {info['best_eval_loss']} | {info['gpu']} | {info['precision']}")

model_card = f"""---
base_model: {a.model}
library_name: peft
language:
- hi
tags:
- ner
- hindi
- naamapadam
- lora
- json-extraction
---
# Hindi NER as JSON ({a.model} + LoRA)

Fine-tuned LoRA adapter for extracting named entities (`PER`, `ORG`, `LOC`) from Hindi sentences as strict JSON:
`{{"entities": [{{"text": "...", "type": "PER|ORG|LOC"}}]}}`

## Training summary
- **Base model:** `{a.model}`
- **Train / Validation rows:** {info['train_rows']:,} / {info['val_rows']:,} (checkpoint selected on validation loss only; test split never used)
- **LoRA config:** `r={a.r}`, `alpha={2 * a.r}`, `dropout={a.lora_dropout}`, targets `{", ".join(sorted(lcfg.target_modules))}`
- **Training args:** `epochs={a.epochs}`, `lr={a.lr}`, `batch_size={a.bs}`, `grad_accum={a.ga}`, `seed={a.seed}`, `qlora={a.qlora}`
- **Hardware & precision:** `{info['gpu']}` ({info['precision']}), wall time `{secs/60:.1f} min`
- **Best validation loss:** `{info['best_eval_loss']}`

## Reproduce test predictions
```bash
python run_inference.py --model {a.model} --mode sft --adapter {a.hub_id or (a.out + "/best")} --out ft_raw.jsonl
python 04_evaluate.py --raw ft_raw.jsonl --name finetuned --pred_out predictions.jsonl
```
"""
with open(a.out + "/best/README.md", "w", encoding="utf-8") as f:
    f.write(model_card)

if a.hub_id:
    tr.push_to_hub()
    try:
        from huggingface_hub import ModelCard
        ModelCard(model_card).push_to_hub(a.hub_id)
    except Exception as e:
        print("Could not push model card automatically, upload", a.out + "/best/README.md manually:", e)
