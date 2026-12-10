# llms-for-research

This project checks scientific claims against structured papers. The baseline makes one Qwen request per claim. The agent searches the paper with BM25, verifies the claim, and checks its decision in a separate request.

## Setup

Install `uv` and run the commands from the repository root on Linux or macOS. The project selects Python 3.12 via `.python-version`. `uv` creates `.venv` and installs the environment from `uv.lock`.

```sh
uv sync --locked
```

Install the `baseline` extra to add Transformers and PyTorch.

```sh
uv sync --locked --extra baseline
```

The baseline loads [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) through Transformers at the revision pinned in `src/llms_for_research/baseline.py`. It downloads that revision on first use. Pass `--model-dir /path/to/snapshot` to use an existing snapshot. On a supported Linux CUDA system, use `--device cuda --quantization nf4` to reproduce the archived baseline's quantization. The `auto` defaults select the device and use NF4 only on CUDA.

For the agent, install Ollama and start it with `ollama serve` if needed. Then fetch the configured model.

```sh
ollama pull qwen3.5:9b-q4_K_M
```

The agent connects to `127.0.0.1:11434` and only needs the Python standard library. `--check-inputs` and the tests also run without loading either model.

## Corpus and runs

[`paper_sources.jsonl`](data/submission/paper_sources.jsonl) records the original versions and links to the publications. [`data/papers/`](data/papers/) contains the structured full texts used by the runners. Each row in [`inputs.jsonl`](data/submission/inputs.jsonl) points to its paper JSON by `article_path`. Paths in the inputs are relative to the repository root, and every evidence ID refers to a block in that paper.

```sh
uv run --locked python run.py --check-inputs
uv run --locked --extra baseline python run.py --method baseline \
  --input data/submission/inputs.jsonl --output outputs/llm_raw.jsonl
uv run --locked python run.py --method agent \
  --input data/submission/inputs.jsonl --output outputs/agent_raw.jsonl
```

These commands check one claim per method with separate output and log paths.

```sh
uv run --locked --extra baseline python run.py --method baseline --instance-id adalora_01 \
  --output outputs/baseline_smoke.jsonl --log-dir logs/baseline/smoke
uv run --locked python run.py --method agent --instance-id adalora_01 \
  --output outputs/agent_smoke.jsonl --log-dir logs/agent/smoke
```

The baseline writes `run.json` and per-claim response files to `logs/baseline/` by default. Use a fresh `--log-dir` for a new run. `--resume-from` requires matching inputs, corpus, and runtime settings. The agent names its log `<output-stem>.jsonl` and writes it under `--log-dir`, which defaults to `logs/`. Use a fresh output and log path for a new run. If the output already exists, the agent skips its existing `instance_id` values. Saved experiment results are tracked under [`data/submission/`](data/submission/) and [`logs/`](logs/).

## Checks and scoring

```sh
uv run --locked python -m unittest discover -s tests -q
uv run --locked python scripts/score.py --data-dir data/submission --include-corrections
uv run --locked python scripts/score.py --data-dir data/submission --paper-id 155 --include-corrections
```

Scoring requires `final_annotations.jsonl` and both raw output files. `--include-corrections` also requires both corrected files with recorded human time. `--paper-id 155` selects the six control claims from AdaLoRA. Each run requires the records for the selected claims. Counts are included for evidence precision and recall, verdict accuracy, and human corrections. A metric with a zero denominator has JSON value `null`.

Run the submission checks from the repository root.

```sh
uv run --locked python scripts/validate.py --kind paper --path data/papers/paper_155.json
uv run --locked python scripts/validate.py --kind input --path data/submission/inputs.jsonl
uv run --locked python scripts/validate.py --kind prediction \
  --path data/submission/agent_raw.jsonl --inputs data/submission/inputs.jsonl
uv run --locked python scripts/validate.py --kind prediction \
  --path data/submission/llm_raw.jsonl --inputs data/submission/inputs.jsonl
uv run --locked python scripts/check_submission.py --data-dir data/submission
```

## Agent robustness

Prepare the eight original inputs and check their mapping to the 16 variants. Run both batches with the same agent version and model settings after a participant has confirmed equivalence in the manifest.

```sh
uv run --locked python scripts/prepare_agent_robustness.py
uv run --locked python run.py --method agent --input data/robustness/originals.jsonl \
  --output outputs/robust_originals.jsonl --log-dir logs/agent/robustness
uv run --locked python run.py --method agent --input data/robustness/inputs.jsonl \
  --output data/robustness/predictions.jsonl --log-dir logs/agent/robustness
uv run --locked python scripts/score_agent_robustness.py data/robustness/manifest.jsonl \
  outputs/robust_originals.jsonl data/robustness/predictions.jsonl data/submission/final_annotations.jsonl
```
