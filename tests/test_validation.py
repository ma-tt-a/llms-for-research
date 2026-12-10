import tempfile
import unittest
from pathlib import Path

from src.llms_for_research.validation import (
    parse_json,
    read_jsonl,
    validate_annotation,
    validate_claim_input,
    validate_paper,
    validate_prediction,
    validate_review,
)


PAPER = {
    "paper_id": "paper",
    "title": "Synthetic paper",
    "blocks": [{"bid": "b01", "text": "The result is 82%.", "section": "Results", "page": 1, "kind": "text"}],
}
PREDICTION = {
    "instance_id": "claim_01",
    "verdict": "warranted",
    "confidence": 0.9,
    "predicted_eids": ["b01"],
    "issue_tags": [],
    "rationale_short": "The source reports 82%.",
}
ANNOTATION = {
    "instance_id": "claim_01",
    "method": "manual",
    "verdict": "warranted",
    "supporting_eids": ["b01"],
    "rationale": "The source reports 82%.",
    "annotator_id": "author",
    "reviewer_id": None,
    "changes_from_raw": [],
    "review_status": "resolved",
    "human_minutes": 10,
}


class ValidationTests(unittest.TestCase):
    def test_strict_json_and_jsonl(self):
        for invalid in ('{"x": {"y": 1, "y": 2}}', '{"a": NaN}', '{"a": 1e309}'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_json(invalid)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text('{"instance_id": "x"}\n{"instance_id": "x"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "rows.jsonl:2: duplicate instance_id"):
                read_jsonl(path)
            path.write_text('{"instance_id": "x"}\n\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "rows.jsonl:2:"):
                read_jsonl(path)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                read_jsonl(path)

    def test_paper_and_input_identity(self):
        self.assertIs(validate_paper(PAPER, "paper"), PAPER)
        with self.assertRaisesRegex(ValueError, "paper_id mismatch"):
            validate_paper(PAPER, "other")
        with self.assertRaisesRegex(ValueError, "duplicate bid"):
            validate_paper({**PAPER, "blocks": PAPER["blocks"] * 2})
        row = dict(instance_id="claim_01", paper_id="paper", article_path="paper.json",
                   claim={"text": "The score is 82%."})
        self.assertIs(validate_claim_input(row), row)
        with self.assertRaisesRegex(ValueError, "unexpected supporting_eids"):
            validate_claim_input({**row, "claim": {**row["claim"], "supporting_eids": ["b01"]}})

    def test_prediction_evidence_is_contextual(self):
        self.assertIs(validate_prediction(PREDICTION, PAPER), PREDICTION)
        self.assertIs(validate_prediction(PREDICTION, allowed_bids={"b01"}), PREDICTION)
        with self.assertRaisesRegex(ValueError, "instance_id mismatch"):
            validate_prediction(PREDICTION, PAPER, expected_instance_id="other")
        with self.assertRaisesRegex(ValueError, "unknown bids"):
            validate_prediction(PREDICTION, PAPER, allowed_bids={"b02"})
        with self.assertRaisesRegex(ValueError, "unknown bids"):
            validate_prediction({**PREDICTION, "predicted_eids": ["b02"]}, PAPER, allowed_bids={"b02"})
        with self.assertRaisesRegex(ValueError, "confidence"):
            validate_prediction({**PREDICTION, "confidence": True}, PAPER)
        with self.assertRaisesRegex(ValueError, "requires evidence"):
            validate_prediction({**PREDICTION, "predicted_eids": []}, PAPER)

    def test_incomplete_annotations_preserve_draft_evidence_checks(self):
        self.assertIs(validate_annotation(ANNOTATION, PAPER), ANNOTATION)
        draft = {**ANNOTATION, "verdict": None, "rationale": None, "human_minutes": None}
        self.assertIs(validate_annotation(draft, PAPER, require_complete=False), draft)
        with self.assertRaisesRegex(ValueError, "incomplete annotation:.*human_minutes"):
            validate_annotation(draft, PAPER)
        with self.assertRaisesRegex(ValueError, "unknown bids"):
            validate_annotation({**draft, "supporting_eids": ["b02"]}, PAPER, require_complete=False)
        final = {**ANNOTATION, "method": "final", "reviewer_id": "author"}
        with self.assertRaisesRegex(ValueError, "different reviewer"):
            validate_annotation(final, PAPER)

    def test_review_requires_independence_and_explicit_booleans(self):
        review = dict(instance_id="claim_01", author_id="author", reviewer_id="reviewer",
                      agreed=True, source_checked=False, note="Source check pending.")
        self.assertIs(validate_review(review), review)
        with self.assertRaisesRegex(ValueError, "different participant"):
            validate_review({**review, "reviewer_id": "author"})
        with self.assertRaisesRegex(ValueError, "expected a boolean"):
            validate_review({**review, "source_checked": 0})


if __name__ == "__main__":
    unittest.main()
