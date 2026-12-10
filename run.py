"""Run SciAudit's one-pass LLM baseline."""
import argparse
import sys
from pathlib import Path

from src.llms_for_research.baseline import REVISION, ROOT, check_inputs, run


def main():
    parser = argparse.ArgumentParser(description="Scientific claim audit with Qwen3.5-9B")
    parser.add_argument("--method", choices=["baseline"], default="baseline")
    parser.add_argument("--input", type=Path, default=ROOT / "data/submission/inputs.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--instance-id", help="Run a one-claim pilot and use separate default output paths")
    parser.add_argument("--model-dir", type=Path, help="Local HF snapshot of Qwen/Qwen3.5-9B")
    parser.add_argument("--revision", default=REVISION, help="HF revision when downloading the model")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--quantization", choices=["auto", "none", "nf4"], default="auto",
                        help="Auto uses 4-bit NF4 on CUDA and unquantized weights otherwise")
    parser.add_argument("--resume-from", type=Path, help="Read checkpoints from a previous log directory")
    parser.add_argument("--context", type=int, default=4096, help="Total token budget, including the answer")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--check-inputs", action="store_true", help="Validate the input and corpus offline, then exit")
    args = parser.parse_args()
    try:
        cases = check_inputs(args.input)
        output_dir = Path("outputs")
        log_dir = Path("logs/baseline")
        if args.instance_id is not None:
            cases = [(row, paper) for row, paper in cases if row["instance_id"] == args.instance_id]
            if not cases:
                raise ValueError(f"unknown instance_id: {args.instance_id}")
            output_dir = output_dir / "pilot" / args.instance_id
            log_dir = log_dir / "pilot" / args.instance_id
        args.output = args.output or output_dir / "llm_raw.jsonl"
        args.log_dir = args.log_dir or log_dir
        for paper_id, paper in {row["paper_id"]: paper for row, paper in cases}.items():
            count = sum(row["paper_id"] == paper_id for row, _ in cases)
            print(f"{paper_id}: {count} claims, {len(paper['blocks'])} blocks", flush=True)
        if not args.check_inputs:
            if not 0 < args.max_new_tokens < args.context:
                parser.error("require 0 < --max-new-tokens < --context")
            run(args, cases)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        sys.exit(f"SciAudit: {exc}")


if __name__ == "__main__":
    main()
