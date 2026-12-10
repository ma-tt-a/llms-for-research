"""Run either claim-checking method on the shared inputs."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from src.llms_for_research.baseline import REVISION, ROOT, check_inputs, run
from src.llms_for_research.paper_loader import load_paper


def run_agent(args, cases):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    output_path = args.output.resolve()
    log_dir = args.log_dir.resolve() if args.log_dir is not None else ROOT / "logs"
    log_path = log_dir / f"{output_path.stem}.jsonl"
    if args.input.resolve() == log_path.resolve():
        raise ValueError("input and agent log must be distinct files")

    def invoke(input_path):
        return subprocess.call(
            [sys.executable, str(ROOT / "run_agent.py"), "--method", "agent",
             "--input", str(input_path), "--output", str(output_path), "--log-dir", str(log_dir)],
            cwd=ROOT, env=env,
        )

    if args.instance_id is None:
        return invoke(args.input.resolve())

    with TemporaryDirectory(prefix="llms-for-research-agent-") as directory:
        input_path = Path(directory) / "inputs.jsonl"
        input_path.write_text(json.dumps(cases[0][0], ensure_ascii=False) + "\n", encoding="utf-8")
        return invoke(input_path)


def main():
    parser = argparse.ArgumentParser(description="Scientific claim audit with Qwen3.5-9B")
    parser.add_argument("--method", choices=["baseline", "agent"], default="baseline")
    parser.add_argument("--input", type=Path, default=ROOT / "data/submission/inputs.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--instance-id", help="Run a one-claim pilot and use separate default output paths")
    parser.add_argument("--check-inputs", action="store_true", help="Validate the input and corpus offline, then exit")
    baseline = parser.add_argument_group("baseline options")
    baseline.add_argument("--model-dir", type=Path, help="Local HF snapshot of Qwen/Qwen3.5-9B")
    baseline.add_argument("--revision", help=f"HF revision when downloading the model (default: {REVISION})")
    baseline.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], help="Default: auto")
    baseline.add_argument("--quantization", choices=["auto", "none", "nf4"],
                          help="Auto uses 4-bit NF4 on CUDA and unquantized weights otherwise (default: auto)")
    baseline.add_argument("--resume-from", type=Path, help="Read checkpoints from a previous log directory")
    baseline.add_argument("--context", type=int, help="Total token budget, including the answer (default: 4096)")
    baseline.add_argument("--max-new-tokens", type=int, help="Default: 512")
    args = parser.parse_args()
    baseline_options = {"revision": REVISION, "device": "auto", "quantization": "auto",
                        "context": 4096, "max_new_tokens": 512,
                        "model_dir": None, "resume_from": None}
    if args.method == "agent":
        for option in baseline_options:
            if getattr(args, option) is not None:
                parser.error(f"--{option.replace('_', '-')} is only available with --method baseline")
    else:
        for option, default in baseline_options.items():
            if getattr(args, option) is None:
                setattr(args, option, default)
    try:
        cases = check_inputs(args.input, paper_loader=load_paper)
        output_dir = Path("outputs")
        log_dir = Path("logs/baseline")
        if args.instance_id is not None:
            cases = [(row, paper) for row, paper in cases if row["instance_id"] == args.instance_id]
            if not cases:
                raise ValueError(f"unknown instance_id: {args.instance_id}")
            output_dir = output_dir / "pilot" / args.instance_id
            log_dir = log_dir / "pilot" / args.instance_id
        for paper_id, paper in {row["paper_id"]: paper for row, paper in cases}.items():
            count = sum(row["paper_id"] == paper_id for row, _ in cases)
            print(f"{paper_id}: {count} claims, {len(paper['blocks'])} blocks", flush=True)
        if args.check_inputs:
            return 0
        filename = "llm_raw.jsonl" if args.method == "baseline" else "agent_raw.jsonl"
        if args.method == "agent" and args.instance_id is not None:
            filename = f"agent_{args.instance_id}.jsonl"
        args.output = args.output or output_dir / filename
        if args.input.resolve() == args.output.resolve():
            raise ValueError("input and output must be distinct files")
        if args.method == "agent":
            return run_agent(args, cases)
        args.log_dir = args.log_dir or log_dir
        if not 0 < args.max_new_tokens < args.context:
            parser.error("require 0 < --max-new-tokens < --context")
        run(args, cases)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        sys.exit(f"run.py: {exc}")


if __name__ == "__main__":
    sys.exit(main())
