# Hindi NER as JSON: Fine-Tuning a Small LLM on Noisy Naamapadam Labels

- **Resume:** [View Resume](https://drive.google.com/file/d/1CK6PbW_Oh5mOI9AjJUnyD54mrrDL3nCh/view?usp=sharing)

- **Model (Hugging Face Hub):** [Himani339/hindi-ner-json-lora](https://huggingface.co/Himani339/hindi-ner-json-lora)
- **Dataset (Hugging Face Hub):** [Himani339/naamapadam-hi-ner-json](https://huggingface.co/datasets/Himani339/naamapadam-hi-ner-json)

---

## 1. Model and Hardware

- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct` (**1.54B parameters** as stated on its model card; `1,562,179,072` total parameters in `fp16/fp32` before 4-bit quantization), **Apache 2.0** licence (allows research and commercial use).
- **Why this model & Hindi tokenizer efficiency:**
  Measured on 1,000 Hindi validation sentences (`tokenizer_check.py`):
  | Model | Vocab Size | Tokens / Sentence | Tokens / Word | Chars / Token | Status |
  |---|---:|---:|---:|---:|---|
  | `Qwen/Qwen2.5-1.5B-Instruct` | 151,665 | 99.44 | 4.52 | 1.10 | Selected (ungated, Apache 2.0) |
  | `google/gemma-3-1b-it` | — | — | — | — | Gated repo (403 without access approval) |
  | `meta-llama/Llama-3.2-1B-Instruct` | — | — | — | — | Gated repo (403 without access approval) |

  `Qwen2.5-1.5B-Instruct` is under the 2B parameter limit, has a large 151K BPE vocabulary with strong multilingual/Devanagari coverage (`~4.52` tokens/word, `~1.10` chars/token), and instruction-following capability for strict JSON formatting.
- **Hardware & precision plan:**
  - **GPU:** Kaggle free-tier `Tesla T4` (`15.6 GB` VRAM, Turing `sm_75`).
  - **Precision:** T4 lacks native `bf16` Tensor Cores, so we use **4-bit NF4 QLoRA** (`fp16` compute dtype + `fp32` LoRA weights + `fp16` autocast) with `batch_size=4, grad_accum=8` (effective batch size 32) on a single GPU (`CUDA_VISIBLE_DEVICES=0`). LoRA targets all attention and MLP projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`, `r=16, alpha=32, dropout=0.05` → `18,464,768` trainable parameters, `1.18%`).

---

## 2. Reproduce (Kaggle / Colab / Local)

```bash
pip install -r requirements.txt
huggingface-cli login

# 1. Inspect raw dataset & check dataset card vs data
python 01_inspect.py

# 2. Prepare filtered + unfiltered datasets (leakage removed from both)
python 02_prepare_data.py --n 8000 --out data --hub_repo Himani339/naamapadam-hi-ner-json
python 02_prepare_data.py --n 8000 --out data_unfiltered --no_filter

# 3. Check Hindi tokenizer efficiency
python tokenizer_check.py --models Qwen/Qwen2.5-1.5B-Instruct

# 4. Baseline (5-shot, no fine-tuning)
python run_inference.py --model Qwen/Qwen2.5-1.5B-Instruct --mode fewshot --dtype fp16 --bs 32 --out base_raw.jsonl
python 04_evaluate.py --raw base_raw.jsonl --name base

# 5. Fine-tune (QLoRA on single T4, checkpoint selected on validation loss only)
CUDA_VISIBLE_DEVICES=0 python 03_train.py --model Qwen/Qwen2.5-1.5B-Instruct --data data --out runs/filtered --seed 42 --qlora --bs 4 --ga 8 --hub_id Himani339/hindi-ner-json-lora
CUDA_VISIBLE_DEVICES=0 python 03_train.py --model Qwen/Qwen2.5-1.5B-Instruct --data data_unfiltered --out runs/unfiltered --seed 42 --qlora --bs 4 --ga 8

# 6. Evaluate & compare
CUDA_VISIBLE_DEVICES=0 python run_inference.py --model Qwen/Qwen2.5-1.5B-Instruct --mode sft --adapter runs/filtered/best --dtype fp16 --bs 32 --out ft_raw.jsonl
python 04_evaluate.py --raw ft_raw.jsonl --name finetuned --pred_out predictions.jsonl --errors_out errors.jsonl
python compare.py --raw_a base_raw.jsonl --raw_b ft_raw.jsonl

CUDA_VISIBLE_DEVICES=0 python run_inference.py --model Qwen/Qwen2.5-1.5B-Instruct --mode sft --adapter runs/unfiltered/best --dtype fp16 --bs 32 --out unf_raw.jsonl
python 04_evaluate.py --raw unf_raw.jsonl --name unfiltered
python compare.py --raw_a unf_raw.jsonl --raw_b ft_raw.jsonl
```

### Reproduce test scores directly from the published Hugging Face adapter
```bash
python 02_prepare_data.py --n 8000 --out data   # builds local data/test.jsonl
python run_inference.py --model Qwen/Qwen2.5-1.5B-Instruct --mode sft --adapter Himani339/hindi-ner-json-lora --dtype fp16 --bs 32 --out ft_raw.jsonl
python 04_evaluate.py --raw ft_raw.jsonl --name finetuned --pred_out predictions.jsonl
python scorer.py predictions.jsonl data/test.jsonl
```

Code sanity check (CPU, no Hub): `python -m pytest -q tests` (`12 passed`).

---

## 3. Dataset Card vs. Actual Data (`ai4bharat/naamapadam`, `hi`)

Verified programmatically in [01_inspect.py](file:///c:/Users/himan/Downloads/ner-hindi%20(1)/ner-hindi/01_inspect.py) (`inspection_report.json`):

- **Loader & schema mismatch:** `datasets.load_dataset("ai4bharat/naamapadam", "hi")` fails in modern `datasets` because the repo uses a legacy loading script. The actual data lives in `data/hi_IndicNER_v1.0.zip` with keys `words`/`ner` (which the legacy script renamed to `tokens`/`ner_tags`).
- **Licence mismatch:** The dataset card says **CC0**, whereas the upstream loading script header says **CC BY-NC 4.0**.
- **Row counts:** `train = 985,787`, `validation = 13,460`, `test = 867` — **all three match** the assessment table (though the HF card's "Data Splits" section still says *"to be updated"*).
- **Noise & duplication inside splits:**
  | Split | Rows | Exact Dups | Near Dups | Invalid BIO | No-Entity Rows | Low Devanagari (<60%) | Conflicting Labels | Multi-token Entity Share |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | `train` | 985,787 | 22,615 | 66,994 | 3,825 | 94,350 (9.6%) | 1,968 | 2 | 45.4% |
  | `validation` | 13,460 | 5 | 17 | 56 | 1,287 (9.6%) | 17 | 0 | 44.9% |
  | `test` | 867 | 3 | 5 | 7 | 124 (14.3%) | 8 | 0 | 53.4% |
- **Cross-split overlap (data leakage):**
  - `train & validation`: **559** exact (**1,696** near-duplicate)
  - `train & test`: **16** exact (**47** near-duplicate)
  - `validation & test`: **357** exact (**364** near-duplicate) — **2.7% of validation rows were in the test set!**

---

## 4. Data Decisions & Filtering Rules

- **Why `N = 8,000` training rows (and `1,000` validation rows):**
  On a free Kaggle T4, 8,000 rows with `effective_batch_size = 32` (`250` optimizer steps) takes ~61 minutes per QLoRA run. This fits comfortably within free-tier session limits while leaving budget for the unfiltered ablation run.
- **Kinds of machine-label errors observed in `train`:**
  1. **Broken BIO sequences** (`3,825` rows): `I-X` appearing after `O` or after a different entity type (from word-alignment projection gaps).
  2. **Script / alignment noise** (`1,968` rows): Sentences with `< 60%` Devanagari characters (English/URLs/garbled alignment) or degenerate 1-char / punctuation-only / >6-token spans.
  3. **Entity type flips**: Same surface string labelled inconsistently (e.g., `LOC` vs `ORG` for states/cities/institutions).
  4. **Missed entities (projection drops)**: High-confidence entity tokens tagged `O` in another sentence when English-to-Hindi word alignment failed.
- **Every rule applied in [02_prepare_data.py](file:///c:/Users/himan/Downloads/ner-hindi%20(1)/ner-hindi/02_prepare_data.py) (`prep_log.json`):**

| Split | Rule | Rows Removed | Rows Left |
|---|---|---:|---:|
| `val` | Drop rows whose sentence (exact or near-duplicate) is in `test` | 364 | 13,096 |
| `val` | Drop near-duplicate rows inside `validation` | 17 | 13,079 |
| `train` | Drop rows in `test` (exact or near-duplicate) | 81 | 985,706 |
| `train` | Drop rows in `validation` (exact or near-duplicate) | 2,538 | 983,168 |
| `train` | Drop near-duplicate rows inside `train` (keep first) | 66,075 | 917,093 |
| `train` | Invalid BIO (`I-X` without preceding `B-X`/`I-X` of same type) | 3,599 | 913,494 |
| `train` | Sentence shorter than 5 or longer than 80 tokens | 32,108 | 881,386 |
| `train` | Less than 60% Devanagari letters | 1,471 | 879,915 |
| `train` | Degenerate entity (no letters / 1 char / >6 tokens) | 22,174 | 857,741 |
| `train` | Entity string (>=20 uses, >=90% one type) labelled with different type | 11,983 | 845,758 |
| `train` | Token that is an entity >=90% of time elsewhere but tagged `O` here | 18,274 | 827,484 |
| `train` | Downsample no-entity sentences to `15%` of `N=8,000` (`1,200` neg + `6,800` pos) | 72,892 | 754,592 → sampled `8,000` |

*(For the unfiltered ablation `data_unfiltered`, only the first 5 leakage/dedup rules were applied, then 8,000 rows were sampled with the same seed `42`; `validation.jsonl` (1,000 rows) and `test.jsonl` (867 rows) are identical.)*

---

## 5. Evaluation Protocol

- **Matching rule:** Strict entity-level exact match on `(norm(text), type)` where `norm()` applies Unicode NFC + whitespace collapse. Multiset (`Counter`) matching is used so duplicate mentions in a sentence must be predicted the right number of times. Overall F1 is micro-averaged across `PER`, `ORG`, `LOC`.
- **Supplementary lenient score:** Also strips ZWJ/ZWNJ and leading/trailing punctuation.
- **Invalid JSON handling:** The first JSON object containing `"entities"` (with valid `text` and `type in {PER, ORG, LOC}`) is extracted. Invalid or truncated JSON is counted in `invalid JSON %` and scored as an empty prediction (`{"entities": []}`), so all gold entities in that sentence become false negatives.
- **Variance:** 95% percentile bootstrap CIs over the 867 test sentences (`n_boot=1000`), plus paired bootstrap (`n_boot=2000`) in [compare.py](file:///c:/Users/himan/Downloads/ner-hindi%20(1)/ner-hindi/compare.py).

---

## 6. Results (Test Split, 867 Sentences)

| System | PER (P / R / F1) | ORG (P / R / F1) | LOC (P / R / F1) | Overall (P / R / F1) | Overall F1 95% CI | Invalid JSON | Hallucinated Spans |
|---|---|---|---|---|---|---:|---:|
| **Base (`Qwen2.5-1.5B-Instruct`, 5-shot)** | 0.348 / 0.378 / **0.363** | 0.275 / 0.343 / **0.305** | 0.459 / 0.394 / **0.424** | 0.354 / 0.374 / **0.363** | `[0.335, 0.389]` | 8.3% (72) | 60 |
| **Fine-tuned (QLoRA, filtered)** | 0.647 / 0.672 / **0.659** | 0.517 / 0.638 / **0.571** | 0.667 / 0.739 / **0.701** | 0.614 / 0.684 / **0.647** | `[0.621, 0.673]` | **1.3%** (11) | 4 |
| **Ablation (QLoRA, unfiltered)** | 0.634 / 0.661 / **0.647** | 0.518 / 0.636 / **0.571** | 0.635 / 0.754 / **0.690** | 0.600 / 0.684 / **0.639** | `[0.613, 0.664]` | **1.0%** (9) | 3 |

- **Gain over baseline (paired bootstrap):** `+0.2838` overall F1, `95% CI [+0.2569, +0.3116]`, share of resamples with `diff <= 0` = `0.0000`. **The gain is clearly larger than sampling noise.**
- *(Lenient F1 was nearly identical: `0.364` base vs `0.648` fine-tuned vs `0.640` unfiltered.)*

---

## 7. Ablation: Filtered vs. Unfiltered Data (Same Size `N=8,000`, Seed `42`, Same Validation)

- **Filtered:** `F1 = 0.647` (`P = 0.614, R = 0.684`), `512` spurious entities, `207` boundary errors.
- **Unfiltered:** `F1 = 0.639` (`P = 0.600, R = 0.684`), `556` spurious entities, `213` boundary errors.
- **Paired bootstrap (`filtered - unfiltered`):** `+0.0079` overall F1, `95% CI [-0.0067, +0.0212]`, `p = 0.1515`.
- **Interpretation:** Data filtering improved precision (`+1.4` points, reducing spurious predictions from `556` to `512`) and lifted `PER` (`+1.2` F1) and `LOC` (`+1.1` F1), while recall stayed identical (`0.684`). However, at `N=8,000` for 1 epoch, the `+0.0079` F1 difference is **not** statistically larger than test-set sampling noise.

---

## 8. Error Analysis (35 Test Errors Inspected Manually)

From `errors.jsonl` (`539` sentences with at least one error; automatic buckets across all 867 test rows: `spurious_entity: 512`, `missed_entity: 291`, `boundary_error: 207`, `type_error: 65`, `boundary_and_type_error: 46`, `invalid_json_sentences: 11`), I read the first **35 error sentences** (`[0]` through `[67]`):

| Error Category | Count (in 35 sentences) | Concrete Examples from `errors.jsonl` | Proposed Fix |
|---|---:|---|---|
| **1. Spurious common nouns / concepts / demonyms** | 14 | `[6]` `लुक ईस्ट पॉलिसी` (ORG), `[11]` `राज्य मंत्रिमंडल` (ORG), `[28]` `कालेज` (ORG), `[33]` `यात्री जहाज`/`ड्रेजर` (LOC), `[50]` `ब्रह्माण्ड` (LOC), `[61]` `पठार` (LOC), `[66]` `इस्राइली` (LOC) | Add hard-negative `O`-tagged examples containing common nouns/demonyms; increase negative-sentence share from `15%` to `25%`. |
| **2. Span boundary mismatch (titles/modifiers)** | 10 | `[8]` `चीनी शॉर्ट - वीडियो मेकिंग ऐप टिकटॉक` vs `टिकटॉक`; `[12]` `श्री प्रणब मुखर्जी` vs `प्रणब मुखर्जी`; `[29]` `श्री रविशंकर प्रसाद` vs `रविशंकर प्रसाद`; `[49]` `अंपायर कुमार धर्मसेना` vs `कुमार धर्मसेना`; `[53]` `पूर्वी उत्तर प्रदेश` vs `उत्तर प्रदेश` | Strip honorifics (`श्री`, `महामहिम`, `अंपायर`) and generic descriptors during training-data alignment to match native-speaker test boundaries. |
| **3. Missed entities (recall gaps)** | 10 | `[0]` `राज्यसभा`, `[10]` `राष्ट्रीय स्वच्छ विद्यालय`, `[14]` `सुल्ताना`, `[15]` `शिकांगों`, `[48]` `मालगो`, `[51]` `सिबिल`, `[55]` `लोकसभा`, `[56]` 3rd `भारत`, `[64]` `एसएसबी` & `सिक्कम` | Train for 2 epochs or scale `N` from `8,000` to `20,000`, and upweight sentences with repeated entity mentions. |
| **4. Entity type confusion (`LOC` ↔ `ORG` ↔ `PER`)** | 5 | `[14]` `पंजाब सरकार` (`ORG`→`पंजाब` `LOC`), `[17]` `पंजाब राज्य` (`ORG`→`LOC`), `[22]` `सिंदरी`/`तलचर`/`रामागुण्डम` (`ORG`/`LOC`→`PER`), `[32]` `नेस्डैक` (`ORG`→`LOC`) | Curate/clean `LOC` vs `ORG` labels for Indian state bodies (`सरकार`/`राज्य`) and financial/industrial acronyms. |
| **5. Truncated / invalid JSON on dense lists** | 1 | `[41]` sentence with 14 entities (`अशोक लीलैंड`, `बीईएमएल`, ...) hit generation limit → `valid_json: False` | Increase `--max_new_tokens` from `256` to `384` or `512` at inference time. |

*(Note: some sentences contain more than one error kind, so category counts sum to 40 across the 35 sentences.)*

---

## 9. Cost

| Run | Avg Tokens / Test Sentence | Inference Time (867 rows) | Sec / Sentence | Peak GPU Memory | Device & Dtype |
|---|---:|---:|---:|---:|---|
| **Base (5-shot)** | 102.36 | 627.4s (10.5 min) | 0.724s | 6.66 GB | Tesla T4, `fp16` |
| **Fine-tuned (0-shot SFT)** | 102.36 | **213.2s (3.6 min)** | **0.246s** | **4.78 GB** | Tesla T4, `fp16` |
| **Unfiltered (0-shot SFT)** | 102.36 | 216.7s (3.6 min) | 0.250s | 4.78 GB | Tesla T4, `fp16` |

Fine-tuning makes inference **~3× faster** than 5-shot prompting because the 5-shot examples (~700 prompt tokens) are no longer needed.
Training wall time on single `Tesla T4`: `61.3 min` (`runs/filtered`, best val loss `0.0742` at step 250) and `63.9 min` (`runs/unfiltered`, best val loss `0.0723` at step 250).

---

## 10. What Did Not Work

1. **Auto-selected `bf16` on Tesla T4:** PyTorch reported `torch.cuda.is_bf16_supported() == True` on Kaggle's T4 (`sm_75`), causing emulated `bf16` inference to run at **3.34s/sentence** (200 val rows took `668.9s`). Checking compute capability `>= 8` and forcing `fp16` cut inference to **0.72s/sentence** (base) and **0.25s/sentence** (SFT).
2. **`DataParallel` + fp32 LoRA on 2× T4:** Without `CUDA_VISIBLE_DEVICES=0`, `Trainer` wrapped the model in `DataParallel` and OOM'd (`Tried to allocate 4.54 GiB` on `14.56 GiB` GPU 0) while gathering `151,665`-vocab logits. Switching to single-GPU QLoRA (`--qlora --bs 4 --ga 8`) resolved the OOM completely.
3. **Kaggle `torchao` conflict:** Kaggle's pre-installed `torchao==0.10.0` raised `ImportError` inside `peft`; fixed by uninstalling `torchao`.
4. **Google Colab Drive quota:** Uploading the notebook to Colab hit `Drive storage quota exceeded`, so all GPU runs were executed on Kaggle's free-tier T4.
5. **Aggressive gains from heuristic filtering at `N=8,000`:** Filtering improved precision (`0.614` vs `0.600`), but the overall F1 delta (`+0.0079`) was within sampling noise (`p = 0.1515`).

---

## 11. Next Steps (With One More Week & a Bigger GPU)

- Run a second/third random seed (`--seed 43, 44`) and train for 2 epochs on `N = 25,000` filtered rows on an A100/L4 (`bf16` native, larger batch size).
- Fix the #1 and #2 error categories directly: add negative-mining for common nouns/demonyms and normalize honorifics (`श्री`, `महामहिम`) in training spans.
- Increase `--max_new_tokens` to `384` to eliminate the remaining `1.3%` truncated-JSON errors on long entity lists.
- Compare against an encoder baseline (`ai4bharat/IndicBERTv2-MLM-only` or `google/muril-base-cased`) for accuracy vs. latency trade-offs.

---

## 12. Resources and Tools

- **Dataset:** Mhaske et al., *Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages* (`ai4bharat/naamapadam`, [arXiv:2212.10168](https://arxiv.org/abs/2212.10168)).
- **Model & Libraries:** `Qwen/Qwen2.5-1.5B-Instruct`, Hugging Face `transformers`, `peft`, `bitsandbytes`, `datasets`, `huggingface_hub`.
- **AI Coding Assistants:** Claude / Antigravity were used to scaffold the pipeline scripts, debug Kaggle T4 `fp16`/QLoRA memory issues, and structure the report; all experiments, outputs, and error analyses were run and verified on the project codebase.
