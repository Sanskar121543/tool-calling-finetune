#!/usr/bin/env bash
# Load-test and score our server (three modes) and vLLM, one at a time, inside WSL.
# Needs models/merged and data/bench/prompts.jsonl.
#   bash scripts/bench.sh
set -euo pipefail
cd "$(dirname "$0")/.."

ENV="$HOME/vllm-env"
PY="$ENV/bin/python"
MODEL="$HOME/toolcall-merged"
export PYTHONPATH="$PWD/src" PYTHONWARNINGS=ignore

rm -rf "$MODEL" && cp -r models/merged "$MODEL"
SERVER=""
stop_server() {
  if [ -n "$SERVER" ]; then
    kill -- -"$SERVER" 2>/dev/null || true
    wait "$SERVER" 2>/dev/null || true
    SERVER=""
    sleep 10
  fi
}
trap stop_server EXIT

wait_for() {
  for _ in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$1/health" >/dev/null && return 0
    kill -0 "$SERVER" 2>/dev/null || break
    sleep 5
  done
  echo "server did not start; see logs/" >&2
  return 1
}

mkdir -p logs results/bench results/env
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > results/env/bench_gpu.csv

for mode in sequential static continuous; do
  setsid "$PY" scripts/serve.py --mode "$mode" --model "$MODEL" --port 8000 > "logs/ours_$mode.log" 2>&1 &
  SERVER=$!
  wait_for 8000
  "$PY" scripts/loadtest.py --url http://127.0.0.1:8000 --model "$MODEL" --name "ours_$mode"
  if [ "$mode" = continuous ]; then
    "$PY" scripts/eval_server.py --url http://127.0.0.1:8000 --model "$MODEL" --name ours_continuous
  fi
  stop_server
done

# --max-model-len and max-num-seqs match our server's limits.
setsid "$ENV/bin/vllm" serve "$MODEL" --port 8001 --dtype bfloat16 --max-model-len 4096 \
  --max-num-seqs 16 --gpu-memory-utilization 0.7 --no-enable-prefix-caching > logs/vllm.log 2>&1 &
SERVER=$!
wait_for 8001
"$PY" scripts/loadtest.py --url http://127.0.0.1:8001 --model "$MODEL" --name vllm
"$PY" scripts/eval_server.py --url http://127.0.0.1:8001 --model "$MODEL" --name vllm
grep -iE "KV cache|model loading took|memory" logs/vllm.log > results/env/vllm_memory.txt || true
stop_server
echo "benchmarks finished"
