import unittest
from scripts.score import score, summarize_corrections
from scripts.score_agent_robustness import compare


class ScoringTests(unittest.TestCase):
    def test_micro_counts_and_empty_evidence(self):
        raw = {"a": {"verdict": "warranted", "predicted_eids": ["b1", "b3"]},
               "b": {"verdict": "insufficient", "predicted_eids": []}}
        gold = {"a": {"verdict": "overclaimed", "supporting_eids": ["b1", "b2"]},
                "b": {"verdict": "insufficient", "supporting_eids": []}}
        result = score(["a", "b"], raw, gold)
        self.assertEqual(result["evidence_precision"]["value"], .5)
        self.assertEqual(result["evidence_recall"]["value"], .5)
        self.assertEqual(result["verdict_accuracy"]["numerator"], 1)
        self.assertEqual(result["errors"][0]["missed_bids"], ["b2"])
        empty = score(["b"], raw, gold)
        self.assertIsNone(empty["evidence_precision"]["value"])

    def test_rationale_only_change_counts_once(self):
        raw = {"a": {"verdict": "warranted", "predicted_eids": ["b1"], "rationale_short": "Wrong number"}}
        corrected = {"a": {"verdict": "warranted", "supporting_eids": ["b1"],
                           "rationale": "Correct number", "method": "agent_corrected", "human_minutes": 10}}
        result = summarize_corrections(["a"], raw, corrected, "agent_corrected")
        self.assertEqual(result["changed_records"]["numerator"], 1)
        self.assertEqual(result["changed_rationales"]["numerator"], 1)
        self.assertEqual(result["changed_verdicts"]["numerator"], 0)
        self.assertEqual(result["changed_evidence_sets"]["numerator"], 0)

    def test_robustness_is_set_based_and_requires_review(self):
        manifest = {kind: {"source_instance_id": "a", "transformation": kind,
                         "semantic_equivalence_checked": True, "checked_by": "reviewer"}
                    for kind in ("claim_paraphrase", "article_format")}
        original = {"a": {"verdict": "warranted", "predicted_eids": ["b1", "b2"]}}
        variants = {kind: {"verdict": "warranted", "predicted_eids": ["b2", "b1"]} for kind in manifest}
        gold = {"a": {"method": "final", "review_status": "agreed", "verdict": "warranted"}}
        self.assertEqual(compare(manifest, original, variants, gold)["article_format"]["metrics"]["same_bids"]["numerator"], 1)
        manifest["article_format"]["semantic_equivalence_checked"] = False
        with self.assertRaisesRegex(ValueError, "pending"):
            compare(manifest, original, variants, gold)
