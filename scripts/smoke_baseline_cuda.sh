#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync --locked --extra baseline
uv run --locked --extra baseline python -c 'import torch; assert torch.cuda.is_available(), "CUDA GPU required"; print(torch.cuda.get_device_name(0))'
uv run --locked --extra baseline python run.py --method baseline --instance-id adalora_01 \
  --device cuda --quantization nf4 --context 4096 --max-new-tokens 512 \
  --output outputs/baseline_cuda_smoke.jsonl --log-dir logs/baseline/cuda-smoke
uv run --locked python scripts/validate.py --kind prediction \
  --path outputs/baseline_cuda_smoke.jsonl --inputs data/submission/inputs.jsonl
