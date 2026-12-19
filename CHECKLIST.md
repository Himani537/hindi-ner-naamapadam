# Assessment checklist: where each requirement lives, and what only YOU can do

| Doc requirement | Implemented in | Still on you |
|---|---|---|
| Read dataset card, check against data, report mismatches | `01_inspect.py`, README §3 | Fill README §3 from `inspection_report.json` |
| Part 1 baseline, same scorer, test split | `run_inference.py --mode fewshot`, `04_evaluate.py` | Tune prompt on validation; run on test once |
| Model < 2B params, id + count, why, tokenizer efficiency | `tokenizer_check.py` | Pick model; verify count/licence on its model card |
| Part 2: how many rows and why | `--n` in `02_prepare_data.py` | Justify N in README |
| Part 2: kinds of label errors with examples | printed by `01_inspect.py` | Read rows; write examples |
| Part 2: filter/fix/re-weight, each rule + rows removed | `02_prepare_data.py` -> `prep_log.json` | Adjust thresholds after reading data |
| Part 2: overlap/duplicates across ALL three splits | `01_inspect.py`, `02_prepare_data.py` | Report numbers |
| Part 2: BIO -> JSON | `common.py`, `02_prepare_data.py` | |
| Part 2: dataset on Hub with card | `--hub_repo`, `data/DATASET_CARD.md` | Run with your HF login |
| Part 3: LoRA/QLoRA, GPU plan, precision | `03_train.py` (`--qlora`) | Write GPU plan (memory, fp16 vs bf16) |
| Part 3: checkpoint on validation only | `03_train.py` (eval_loss, test never loaded) | |
| Part 3: log config, train/val loss, GPU type, GPU time | `runs/*/train_info.json` | |
| Part 3: model on Hub with card | `--hub_id` | Write model card |
| Part 4.1 P/R/F1 per type + overall, matching rule | `scorer.py`, `04_evaluate.py`, README §5 | |
| Part 4.2 invalid JSON share and how counted | `04_evaluate.py` | |
| Part 4.3 one ablation | filtered vs unfiltered runs | Interpret |
| Part 4.4 variance | bootstrap CI + `compare.py` + 2nd seed | Say if gain > noise |
| Part 4.5 error analysis (>= 30 mistakes) | `errors.jsonl` | Read, group, count, propose fixes |
| Part 4.6 cost: tokens/sentence, inference time | `*.cost.json` | |
| `predictions.jsonl` (test order) | `04_evaluate.py --pred_out` | |
| Part 5 report | `README.md` template | Write it with your numbers |
| Public GitHub repo + resume link | | Push repo, add resume link |
| Cite tools/AI assistants used | README §12 | Keep the citation |
