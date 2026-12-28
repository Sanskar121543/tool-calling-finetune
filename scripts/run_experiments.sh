#!/usr/bin/env bash
# Baseline, both fine-tunes, and every accuracy comparison. Run from the repository root:
#   bash scripts/run_experiments.sh
set -euo pipefail
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python

step() { echo "== $(date '+%F %T') $*"; "$PY" "$@"; }

step scripts/evaluate.py --name baseline
step scripts/train.py --name lora
step scripts/evaluate.py --name lora --adapter models/lora
step scripts/train.py --name qlora --qlora
step scripts/evaluate.py --name qlora --adapter models/qlora

step scripts/merge.py --adapter models/lora --out models/merged
for q in int8 nf4 rtn4; do
  step scripts/evaluate.py --name "lora_$q" --model models/merged --quantize "$q"
done
step scripts/call_decision.py --name base
step scripts/call_decision.py --name lora --model models/merged
echo "== $(date '+%F %T') all experiments finished"
