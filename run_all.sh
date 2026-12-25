#!/usr/bin/env bash
# Runs the whole experiment, from raw data to the final comparison.
set -e
python src/data.py
python src/baseline.py

# 1) Choose the learning rate on the VALIDATION set, with one seed
for lr in 2e-5 5e-5; do python src/finetune.py --lr $lr --seed 42; done
BEST_LR=$(python -c "
import json, glob
runs = [json.load(open(f)) for f in glob.glob('results/finbert_lr*_seed42.json')]
print(max(runs, key=lambda r: r['val']['macro_f1'])['lr'])")
echo "Best learning rate on validation: $BEST_LR"

# 2) Repeat with two other seeds to measure how much the score moves by chance
for seed in 43 44; do python src/finetune.py --lr $BEST_LR --seed $seed; done

python src/evaluate.py
