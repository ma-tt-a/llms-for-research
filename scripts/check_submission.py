"""Check required submission files, coverage, and cross-file consistency."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llms_for_research.baseline import check_inputs
from src.llms_for_research.validation import (
    read_jsonl,
    validate_annotation,
    validate_prediction,
    validate_review,
)

ANNOTATION_FILES = {
    "manual.jsonl": "manual",
    "llm_corrected.jsonl": "llm_corrected",
    "agent_corrected.jsonl": "agent_corrected",
    "final_annotations.jsonl": "final",
}


def read_required(path, expected, problems, *, id_field="instance_id"):
    try:
        rows = read_jsonl(path, id_field=id_field)
    except FileNotFoundError:
        problems.append(f"{path.name}: missing file ({len(expected)} expected records)")
        return []
    except (OSError, ValueError) as exc:
        problems.append(f"{path.name}: {exc}")
        return []
    actual = {row[id_field] for row in rows}
    for reason, ids in (("missing", expected - actual), ("unexpected", actual - expected)):
        if ids:
            problems.append(f"{path.name}: {reason} {len(ids)} records: {', '.join(sorted(ids))}")
    return [row for row in rows if row[id_field] in expected]


def check_records(name, rows, key, validator, problems):
    grouped = defaultdict(list)
    for row in rows:
        try:
            validator(row)
        except ValueError as exc:
            grouped[str(exc)].append(row[key])
    for problem, ids in grouped.items():
        problems.append(f"{name}: {problem}: {', '.join(sorted(ids))}")
    bad_ids = {instance for ids in grouped.values() for instance in ids}
    return {row[key]: row for row in rows if row[key] not in bad_ids}


def validate_source(row):
    for key in ("title", "source", "version"):
        value = row.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing or invalid {key}")
    authors = row.get("authors")
    if not isinstance(authors, list) or not authors or any(
        not isinstance(author, str) or not author.strip() for author in authors
    ):
        raise ValueError("missing or invalid authors")
    if type(row.get("year")) is not int or row["year"] <= 0:
        raise ValueError("missing or invalid year")


def check_submission(data_dir):
    cases = check_inputs(data_dir / "inputs.jsonl")
    papers = {row["instance_id"]: paper for row, paper in cases}
    expected = papers.keys()
    problems = []

    def check_file(name, validator, ids=expected, key="instance_id"):
        rows = read_required(data_dir / name, ids, problems, id_field=key)
        return check_records(name, rows, key, validator, problems)

    def check_annotation(row, method):
        if row.get("method") != method:
            raise ValueError(f"expected method={method}")
        validate_annotation(row, papers[row["instance_id"]])

    def check_review(row):
        validate_review(row)
        if not row["source_checked"]:
            raise ValueError("original paper has not been checked")

    paper_ids = {paper["paper_id"] for paper in papers.values()}
    check_file("paper_sources.jsonl", validate_source, paper_ids, "paper_id")
    for filename in ("llm_raw.jsonl", "agent_raw.jsonl"):
        check_file(filename, lambda row: validate_prediction(row, papers[row["instance_id"]]))
    annotations = {
        filename: check_file(filename, lambda row: check_annotation(row, method))
        for filename, method in ANNOTATION_FILES.items()
    }
    reviews = check_file("reviews.jsonl", check_review)
    manual = annotations["manual.jsonl"]
    final = annotations["final_annotations.jsonl"]
    for instance, review in reviews.items():
        if instance in manual and review["author_id"] != manual[instance]["annotator_id"]:
            problems.append(f"reviews.jsonl: {instance}: author_id differs from the manual annotator")
        if instance in final:
            annotation = final[instance]
            if (annotation["annotator_id"], annotation["reviewer_id"]) != (
                review["author_id"], review["reviewer_id"]
            ):
                problems.append(f"final_annotations.jsonl: {instance}: participants differ from the review")

    return len(papers), problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/submission")
    args = parser.parse_args()
    try:
        count, problems = check_submission(args.data_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    if problems:
        parser.exit(1, f"Incomplete submission ({count} claims):\n" + "\n".join(f"- {p}" for p in problems) + "\n")
    print(f"OK: complete submission for {count} claims")


if __name__ == "__main__":
    main()
