"""Validate project records and evidence references without model dependencies."""

import json
import math
import re
from pathlib import Path


VERDICTS = frozenset({"warranted", "overclaimed", "contradicted", "insufficient"})
TAGS = frozenset({
    "numerical_inconsistency",
    "unsupported_generalization",
    "evidence_missing_or_incomplete",
    "comparison_not_supported",
    "mismatched_experimental_conditions",
    "other",
})
BLOCK_KINDS = frozenset({"text", "table", "caption", "heading", "other"})
METHODS = frozenset({"manual", "llm_corrected", "agent_corrected", "final"})
REVIEW_STATUSES = frozenset({"draft", "agreed", "resolved", "disputed"})


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"nonfinite JSON number {value!r}")


def _finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        _invalid_constant(value)
    return parsed


def parse_json(text):
    """Parse JSON without silently accepting duplicate keys or nonfinite numbers."""
    return json.loads(text, object_pairs_hook=_unique_keys,
                      parse_constant=_invalid_constant, parse_float=_finite_float)


def read_json(path):
    path = Path(path)
    try:
        return parse_json(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def read_jsonl(path, *, id_field="instance_id"):
    """Read UTF-8 records and check the uniqueness of their record IDs."""
    path = Path(path)
    result, seen = [], set()
    try:
        with path.open(encoding="utf-8") as file:
            for number, line in enumerate(file, 1):
                try:
                    row = parse_json(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected an object")
                    identity = row.get(id_field)
                    _text(identity, id_field)
                    if identity in seen:
                        raise ValueError(f"duplicate {id_field} {identity!r}")
                    seen.add(identity)
                    result.append(row)
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
    except UnicodeError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return result


def _fields(record, required, name, optional=()):
    if not isinstance(record, dict):
        raise ValueError(f"{name}: expected an object")
    missing = required - record.keys()
    extra = record.keys() - required - set(optional)
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing {', '.join(sorted(missing))}")
        if extra:
            details.append(f"unexpected {', '.join(sorted(map(str, extra)))}")
        raise ValueError(f"{name}: invalid fields ({' / '.join(details)})")


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field}: expected nonempty text")


def _instance_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"invalid instance_id {value!r}")


def _choice(value, allowed, field):
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"invalid {field} {value!r}")


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _ids(values, field):
    if (not isinstance(values, list)
            or not all(isinstance(value, str) and value.strip() for value in values)
            or len(values) != len(set(values))):
        raise ValueError(f"{field}: expected a list of unique nonempty strings")


def validate_paper(paper, expected_paper_id=None):
    """Check article structure, stable block IDs and the expected article identity."""
    _fields(paper, {"paper_id", "title", "blocks"}, "paper", {"source"})
    _text(paper["paper_id"], "paper_id")
    if expected_paper_id is not None and paper["paper_id"] != expected_paper_id:
        raise ValueError(f"paper_id mismatch: expected {expected_paper_id!r}, got {paper['paper_id']!r}")
    if not isinstance(paper["title"], str) or not paper["title"].strip():
        raise ValueError("missing paper title")

    if "source" in paper:
        source = paper["source"]
        _fields(source, set(), "source", {"url", "doi", "authors", "year"})
        for field in ("url", "doi"):
            if field in source and not isinstance(source[field], str):
                raise ValueError(f"source.{field}: expected text")
        authors = source.get("authors", [])
        if not isinstance(authors, list) or not all(isinstance(a, str) for a in authors):
            raise ValueError("source.authors: expected a list of names")
        if "year" in source and (type(source["year"]) is not int or source["year"] < 1800):
            raise ValueError("source.year: expected an integer of at least 1800")

    if not isinstance(paper["blocks"], list) or not paper["blocks"]:
        raise ValueError("expected a nonempty block list")
    seen = set()
    for number, block in enumerate(paper["blocks"], 1):
        _fields(block, {"bid", "text", "section", "kind", "page"},
                f"missing block content at block {number}", {"label"})
        bid = block["bid"]
        _text(bid, f"block {number} bid")
        _text(block["text"], f"{bid} text")
        _text(block["section"], f"{bid} section")
        _choice(block["kind"], BLOCK_KINDS, f"{bid} kind")
        page = block["page"]
        if not ((type(page) is int and page >= 1) or (isinstance(page, str) and page.strip())):
            raise ValueError(f"{bid}: invalid page number")
        if block.get("label") is not None and not isinstance(block["label"], str):
            raise ValueError(f"{bid}: invalid block label")
        if bid in seen:
            raise ValueError(f"duplicate bid {bid!r}")
        seen.add(bid)
    return paper


def validate_claim_input(record):
    _fields(record, {"instance_id", "paper_id", "article_path", "claim"}, "input")
    _instance_id(record["instance_id"])
    _text(record["paper_id"], "paper_id")
    _text(record["article_path"], "article_path")
    claim = record["claim"]
    _fields(claim, {"text"}, "claim", {"claim_type", "source_location", "scope"})
    _text(claim["text"], "claim.text")
    if "claim_type" in claim:
        _text(claim["claim_type"], "claim.claim_type")
    for field in ("source_location", "scope"):
        if field in claim and not isinstance(claim[field], str):
            raise ValueError(f"claim.{field}: expected text")
    return record


def _evidence(values, allowed, field, verdict):
    _ids(values, field)
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"{field}: unknown bids {', '.join(sorted(unknown))}")
    if verdict not in (None, "insufficient") and not values:
        raise ValueError(f"{field}: verdict {verdict!r} requires evidence")


def validate_prediction(record, paper=None, *, expected_instance_id=None, allowed_bids=None):
    """Check one prediction against the article and an optional set of shown blocks."""
    _fields(record, {"instance_id", "verdict", "confidence", "predicted_eids",
                     "issue_tags", "rationale_short"}, "prediction")
    _instance_id(record["instance_id"])
    if expected_instance_id is not None and record["instance_id"] != expected_instance_id:
        raise ValueError(f"instance_id mismatch: expected {expected_instance_id!r}, got {record['instance_id']!r}")
    _choice(record["verdict"], VERDICTS, "verdict")
    if not _number(record["confidence"]) or not 0 <= record["confidence"] <= 1:
        raise ValueError("invalid confidence: expected a finite number from 0 to 1")
    if paper is None and allowed_bids is None:
        raise ValueError("prediction validation requires a paper or allowed_bids")
    candidates = set(allowed_bids) if allowed_bids is not None else None
    if paper is not None:
        bids = {block["bid"] for block in paper["blocks"]}
        candidates = bids if candidates is None else bids & candidates
    _evidence(record["predicted_eids"], candidates, "predicted_eids", record["verdict"])
    _ids(record["issue_tags"], "issue_tags")
    for tag in record["issue_tags"]:
        _choice(tag, TAGS, "issue_tags value")
    _text(record["rationale_short"], "rationale_short")
    return record


def validate_annotation(record, paper, *, require_complete=True):
    """Check an annotation and optionally allow not-yet-entered work in snapshots."""
    _fields(record, {"instance_id", "method", "verdict", "supporting_eids", "rationale",
                     "annotator_id", "reviewer_id", "changes_from_raw", "review_status",
                     "human_minutes"}, "annotation")
    _instance_id(record["instance_id"])
    _choice(record["method"], METHODS, "method")
    _text(record["annotator_id"], "annotator_id")
    reviewer = record["reviewer_id"]
    if reviewer is not None:
        _text(reviewer, "reviewer_id")

    required = ("verdict", "rationale", "review_status", "human_minutes")
    absent = [field for field in required if record[field] is None]
    if require_complete and absent:
        raise ValueError(f"incomplete annotation: missing {', '.join(absent)}")
    verdict = record["verdict"]
    if verdict is not None:
        _choice(verdict, VERDICTS, "verdict")
    _evidence(record["supporting_eids"], {block["bid"] for block in paper["blocks"]},
              "supporting_eids", verdict)
    if record["rationale"] is not None:
        _text(record["rationale"], "rationale")
    status = record["review_status"]
    if status is not None:
        _choice(status, REVIEW_STATUSES, "review_status")
    minutes = record["human_minutes"]
    if minutes is not None and (not _number(minutes) or minutes < 0):
        raise ValueError("invalid human_minutes: expected a finite nonnegative number")

    changes = record["changes_from_raw"]
    if not isinstance(changes, list) or not all(isinstance(change, str) for change in changes):
        raise ValueError("changes_from_raw: expected a list of strings")
    if record["method"] == "manual" and changes:
        raise ValueError("changes_from_raw: manual annotations must have an empty list")
    if record["method"] == "final":
        if reviewer == record["annotator_id"] or (reviewer is None and require_complete):
            raise ValueError("reviewer_id: final annotation requires a different reviewer")
        if require_complete and status not in {"agreed", "resolved"}:
            raise ValueError("review_status: final annotation requires agreed or resolved")
    return record


def validate_review(record):
    _fields(record, {"instance_id", "author_id", "reviewer_id", "agreed", "source_checked", "note"}, "review")
    _instance_id(record["instance_id"])
    for field in ("author_id", "reviewer_id", "note"):
        _text(record[field], field)
    if record["author_id"] == record["reviewer_id"]:
        raise ValueError("reviewer_id: independent review requires a different participant")
    for field in ("agreed", "source_checked"):
        if type(record[field]) is not bool:
            raise ValueError(f"{field}: expected a boolean")
    return record
