#!/usr/bin/env bash
# CPU smoke test of the WHOLE pipeline on synthetic data + a tiny random model. Checks plumbing, not model quality. ~3 min.
set -euo pipefail; cd "$(dirname "$0")/.."; export HF_HUB_OFFLINE=1; S=/tmp/smoke
python -m pytest -q tests
python tests/make_smoke_assets.py $S
python 01_inspect.py --local_dir $S/raw > /dev/null
python 02_prepare_data.py --n 1500 --n_val 200 --out $S/data --local_dir $S/raw
python 02_prepare_data.py --n 1500 --n_val 200 --out $S/data_unf --no_filter --local_dir $S/raw
python 03_train.py --model $S/tiny --data $S/data --out $S/runs/f --epochs 3 --lr 3e-3 --bs 8 --ga 1 --eval_steps 20 --max_len 400
python run_inference.py --model $S/tiny --adapter $S/runs/f/best --mode sft --split_file $S/data/test.jsonl --out $S/ft_raw.jsonl --max_new_tokens 120
python run_inference.py --model $S/tiny --mode fewshot --split_file $S/data/test.jsonl --shots_file $S/data/validation.jsonl --out $S/base_raw.jsonl --max_new_tokens 120
python 04_evaluate.py --raw $S/ft_raw.jsonl --name smoke --test $S/data/test.jsonl --pred_out $S/predictions.jsonl --errors_out $S/errors.jsonl --n_boot 100
python compare.py --raw_a $S/base_raw.jsonl --raw_b $S/ft_raw.jsonl --test $S/data/test.jsonl --n_boot 100
echo "SMOKE TEST PASSED"
