"""Validate a paper, claim input, or predictions and their evidence references."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llms_for_research.baseline import check_inputs
from src.llms_for_research.validation import read_json, read_jsonl, validate_paper, validate_prediction


def validate_predictions(path, inputs):
    papers = {claim["instance_id"]: paper for claim, paper in check_inputs(inputs)}
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"{path}: no predictions")
    for row in rows:
        instance = row["instance_id"]
        if instance not in papers:
            raise ValueError(f"{path}: unknown instance_id {instance!r}")
        try:
            validate_prediction(row, papers[instance])
        except ValueError as exc:
            raise ValueError(f"{path}: {instance}: {exc}") from exc
    print(f"OK: {len(rows)} predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("paper", "input", "prediction"), required=True)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=ROOT / "data/submission/inputs.jsonl")
    args = parser.parse_args()
    try:
        if args.kind == "paper":
            paper = validate_paper(read_json(args.path))
            print(f"OK: {paper['paper_id']}, {len(paper['blocks'])} blocks")
        elif args.kind == "input":
            cases = check_inputs(args.path)
            paper_ids = {paper["paper_id"] for _, paper in cases}
            print(f"OK: {len(cases)} claims, {len(paper_ids)} papers")
        else:
            validate_predictions(args.path, args.inputs)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
