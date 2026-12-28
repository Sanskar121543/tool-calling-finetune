#!/usr/bin/env bash
# One-time Linux setup for the vLLM comparison. Run inside WSL:
#   bash scripts/setup_wsl.sh
# The environment lives in the Linux home folder; Windows drives are slow from WSL.
set -euo pipefail
cd "$(dirname "$0")/.."

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

uv venv --python 3.12 "$HOME/vllm-env"
uv pip install --python "$HOME/vllm-env/bin/python" vllm
uv pip install --python "$HOME/vllm-env/bin/python" peft httpx --no-deps

mkdir -p results/env
uv pip freeze --python "$HOME/vllm-env/bin/python" | grep -v '^-e ' > results/env/wsl_requirements.txt
"$HOME/vllm-env/bin/python" -c "import torch, vllm; print(vllm.__version__, torch.__version__, torch.cuda.is_available())"
