"""Compare the submitted raw predictions against the agreed annotations."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.llms_for_research.baseline import ROOT, VERDICTS, check_inputs


def read_records(path, article_bids, evidence_field, required_instances):
    records = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            record = json.loads(line)
            instance = record["instance_id"]
            if instance not in article_bids or instance in records:
                raise ValueError(f"unknown or duplicate instance_id {instance!r}")
            if record["verdict"] not in VERDICTS:
                raise ValueError(f"invalid verdict for {instance}")
            evidence = record[evidence_field]
            if not isinstance(evidence, list) or not all(isinstance(bid, str) for bid in evidence):
                raise ValueError(f"{evidence_field} must be a list of block IDs")
            if len(evidence) != len(set(evidence)) or set(evidence) - article_bids[instance]:
                raise ValueError(f"{evidence_field} contains duplicate or unknown block IDs for {instance}")
            records[instance] = record
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    if missing := required_instances - records.keys():
        raise ValueError(f"{path}: missing predictions or annotations for {', '.join(sorted(missing))}")
    return records


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def score(instances, predictions, final):
    matched = predicted_count = agreed_count = correct_verdicts = 0
    classes = defaultdict(Counter)
    errors = []
    for instance in instances:
        expected, prediction = final[instance], predictions[instance]
        actual, predicted = expected["verdict"], prediction["verdict"]
        evidence, found = set(expected["supporting_eids"]), set(prediction["predicted_eids"])
        missed, extra = sorted(evidence - found), sorted(found - evidence)
        matched += len(evidence & found)
        agreed_count += len(evidence)
        predicted_count += len(found)
        correct_verdicts += actual == predicted
        classes[actual][predicted] += 1
        if missed or extra or actual != predicted:
            errors.append({"instance_id": instance, "agreed_verdict": actual,
                           "predicted_verdict": predicted, "missed_bids": missed, "extra_bids": extra})
    return {"evidence_precision": ratio(matched, predicted_count),
            "evidence_recall": ratio(matched, agreed_count),
            "verdict_accuracy": ratio(correct_verdicts, len(instances)),
            "verdict_confusion": {actual: dict(counts) for actual, counts in classes.items()},
            "errors": errors}


def summarize_corrections(instances, predictions, corrected, method):
    changed_verdicts = changed_evidence = added_links = removed_links = 0
    changed_rationales = changed_records = 0
    minutes = []
    for instance in instances:
        raw, human = predictions[instance], corrected[instance]
        duration = human.get("human_minutes")
        if (human.get("method") != method or type(duration) not in (int, float)
                or not math.isfinite(duration) or duration < 0):
            raise ValueError(f"{method}: {instance} needs an annotation with recorded human_minutes")
        previous, current = set(raw["predicted_eids"]), set(human["supporting_eids"])
        changed_verdicts += raw["verdict"] != human["verdict"]
        changed_evidence += previous != current
        added_links += len(current - previous)
        removed_links += len(previous - current)
        rationale_changed = raw["rationale_short"] != human["rationale"]
        changed_rationales += rationale_changed
        changed_records += (raw["verdict"] != human["verdict"] or previous != current or rationale_changed)
        minutes.append(duration)
    return {"changed_records": ratio(changed_records, len(instances)),
            "changed_rationales": ratio(changed_rationales, len(instances)),
            "changed_verdicts": ratio(changed_verdicts, len(instances)),
            "changed_evidence_sets": ratio(changed_evidence, len(instances)),
            "added_evidence_links": added_links, "removed_evidence_links": removed_links,
            "human_minutes_per_claim": ratio(math.fsum(minutes), len(instances))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/submission")
    parser.add_argument("--paper-id", help="Report metrics for only this paper ID")
    parser.add_argument("--include-corrections", action="store_true", help="Also compare with the human corrections")
    args = parser.parse_args()
    try:
        cases = check_inputs(args.data_dir / "inputs.jsonl")
        instances = [row["instance_id"] for row, _ in cases if args.paper_id in (None, row["paper_id"])]
        if not instances:
            raise ValueError(f"no claims for paper_id {args.paper_id!r}")
        bids = {row["instance_id"]: {block["bid"] for block in paper["blocks"]} for row, paper in cases}
        required = set(instances)
        final = read_records(args.data_dir / "final_annotations.jsonl", bids, "supporting_eids", required)
        for instance in instances:
            row = final[instance]
            if (row.get("method") != "final" or row.get("review_status") not in {"agreed", "resolved"}
                    or not row.get("annotator_id") or not row.get("reviewer_id")
                    or row["annotator_id"] == row["reviewer_id"]):
                raise ValueError(f"{instance}: expected a final annotation agreed with another participant")
        results = {"paper_id": args.paper_id, "claims": len(instances), "methods": {}}
        for method, prefix in (("baseline", "llm"), ("agent", "agent")):
            raw = read_records(args.data_dir / f"{prefix}_raw.jsonl", bids, "predicted_eids", required)
            metrics = score(instances, raw, final)
            if args.include_corrections:
                name = f"{prefix}_corrected"
                corrected = read_records(args.data_dir / f"{name}.jsonl", bids, "supporting_eids", required)
                metrics["human_corrections"] = summarize_corrections(instances, raw, corrected, name)
            results["methods"][method] = metrics
        print(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"score: {exc}\n")


if __name__ == "__main__":
    main()
