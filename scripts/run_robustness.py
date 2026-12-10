"""Run paired agent evaluations from the repository root and record configuration hashes."""

import argparse
import json
from pathlib import Path
import sys
import hashlib
import subprocess
from urllib.request import urlopen
from datetime import datetime, timezone

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from llms_for_research.paper_loader import load_paper
from llms_for_research.validation import validate_prediction
from prepare_agent_robustness import prepare
from score_agent_robustness import compare, index


def evidence_result(original, variant):
    before = set(original["predicted_eids"])
    after = set(variant["predicted_eids"])
    return {
        "original_verdict": original["verdict"],
        "variant_verdict": variant["verdict"],
        "same_verdict": original["verdict"] == variant["verdict"],
        "same_bids": before == after,
        "added_bids": sorted(after - before),
        "removed_bids": sorted(before - after),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed_manifest", type=Path)
    parser.add_argument("--gold", type=Path)
    args = parser.parse_args()
    root = Path("data/robustness")
    draft = index(root / "manifest.jsonl", "variant_instance_id")
    reviewed = index(args.reviewed_manifest, "variant_instance_id")
    if draft.keys() != reviewed.keys():
        parser.error("Reviewed manifest must cover exactly the same 16 variants")
    for vid, row in reviewed.items():
        who = row.get("checked_by")
        if row.get("semantic_equivalence_checked") is not True or not isinstance(who, str) or not who.strip() or who.lower().strip() == "codex":
            parser.error(f"Independent team member confirmation pending: {vid}")
        if row != dict(draft[vid], checked_by=who, semantic_equivalence_checked=True):
            parser.error(f"Variant mapping changed: {vid}")
    prepare()
    output = Path("outputs/codex/robustness")
    logs = Path("logs/codex/robustness")
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "run.json"
    with urlopen("http://127.0.0.1:11434/api/tags", timeout=10) as response:
        models = json.load(response)["models"]
    from llms_for_research.agent import MODEL, OPTIONS
    model = next(m for m in models if m["name"] == MODEL)
    code_paths = ["run.py", "run_agent.py", "src/llms_for_research/agent.py",
                  "src/llms_for_research/retrieval.py", "src/llms_for_research/paper_loader.py",
                  "src/llms_for_research/validation.py"]
    input_paths = [root / "originals.jsonl", root / "inputs.jsonl"]
    paper_paths = {row["article_path"] for path in input_paths for row in index(path).values()}
    paths = [*map(Path, code_paths), *input_paths, *map(Path, sorted(paper_paths))]
    identity = {"model": MODEL, "model_digest": model["digest"], "options": OPTIONS,
                "retry_num_predict": 1536, "think": False,
                "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        if previous["identity"] != identity:
            parser.error("Code, inputs, model or settings changed; use a fresh experiment checkout")
    else:
        existing = sum(len(index(output / name)) for name in ("originals.jsonl", "variants.jsonl") if (output / name).exists())
        previous = {"identity": identity,
                    "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                    "git_head_at_recording": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    "predictions_present_when_recorded": existing,
                    "note": "If predictions_present_when_recorded > 0, metadata was captured after the initial common-CLI run started. Per-call requests and responses are preserved in logs."}
        metadata_path.write_text(json.dumps(previous, indent=2) + "\n")
    from run_agent import run
    runs = []
    for inputs, predictions in [(root / "originals.jsonl", output / "originals.jsonl"),
                                (root / "inputs.jsonl", output / "variants.jsonl")]:
        if run(inputs, predictions, logs):
            raise SystemExit("Some predictions failed. Rerun the same command to resume.")
        cases, answers = index(inputs), index(predictions)
        if cases.keys() != answers.keys():
            raise ValueError(f"Incomplete predictions in {predictions}")
        for key, case in cases.items():
            paper = load_paper(case["article_path"], case["paper_id"])
            validate_prediction(answers[key], paper, expected_instance_id=key)
        runs.append(answers)
    originals, variants = runs
    with urlopen("http://127.0.0.1:11434/api/tags", timeout=10) as response:
        after = next(m for m in json.load(response)["models"] if m["name"] == MODEL)
    if after["digest"] != identity["model_digest"]:
        raise ValueError("Model changed during the paired run")
    (root / "predictions.jsonl").write_bytes((output / "variants.jsonl").read_bytes())
    pairs = []
    for vid, row in reviewed.items():
        sid = row["source_instance_id"]
        pairs.append(dict(source=sid, variant=vid, transformation=row["transformation"],
                          **evidence_result(originals[sid], variants[vid])))
    summary = {}
    for kind in sorted({p["transformation"] for p in pairs}):
        group = [p for p in pairs if p["transformation"] == kind]
        summary[kind] = {field: {"count": sum(p[field] for p in group), "total": len(group),
                                  "fraction": sum(p[field] for p in group) / len(group)}
                         for field in ("same_verdict", "same_bids")}
    report = {"metrics": summary, "pairs": pairs}
    if args.gold:
        report["scored_against_final"] = compare(reviewed, originals, variants, index(args.gold))
    (output / "comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))
    print(output / "comparison.json")


if __name__ == "__main__":
    main()
