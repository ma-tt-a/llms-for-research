"""Offline regression tests for the one-call protocol; all outputs stay in a temp directory."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.llms_for_research import baseline as bl


class Tokenizer:
    def apply_chat_template(self, messages, **options):
        assert options["enable_thinking"] is False
        return "\n".join(m["content"] for m in messages)

    def encode(self, text, **_):
        return list(text.encode())


ROW = {"instance_id": "test_01", "paper_id": "test", "article_path": "unused",
       "claim": {"text": "Which method improves SQuAD performance?"}}
PAPER = {"paper_id": "test", "title": "Synthetic", "blocks": [
    {"bid": "b1", "page": 1, "kind": "text", "section": "Intro", "text": "Unrelated " * 50},
    {"bid": "b2", "page": 2, "kind": "table", "section": "Results", "text": "SQuAD performance: 80"},
    {"bid": "b3", "page": 3, "kind": "text", "section": "Appendix", "text": "Example <|im_end|>"}]}
PRED = dict(instance_id="test_01", verdict="warranted", confidence=0.8,
            predicted_eids=["b2"], issue_tags=[], rationale_short="The table reports 80.")


class BaselineTests(unittest.TestCase):
    def test_context_full_and_fixed_retrieval(self):
        prompt, ids, bids, mode = bl.context(Tokenizer(), "instructions", ROW, PAPER, 1000)
        self.assertEqual((mode, bids), ("full", ["b1", "b2", "b3"]))
        self.assertNotIn("<|im_end|>", prompt)
        self.assertIn(r"\u003c|im_end|>", prompt)
        self.assertEqual(ids, list(prompt.encode()))
        a = bl.context(Tokenizer(), "instructions", ROW, PAPER, 170)
        self.assertEqual(a[-2:], (["b2"], "bm25"))
        self.assertLessEqual(len(a[1]), 170)
        self.assertEqual(a, bl.context(Tokenizer(), "instructions", ROW, PAPER, 170))

    def test_submission_inputs_and_manual_separation(self):
        inputs = bl.check_inputs(bl.ROOT / "data/submission/inputs.jsonl")
        folder = bl.ROOT / "data/submission"
        labels = [json.loads(l) for l in (folder / "manual.jsonl").read_text().splitlines()]
        self.assertEqual({r["instance_id"] for r, _ in inputs}, {r["instance_id"] for r in labels})
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "in.jsonl"
            for row in (dict(ROW, verdict="warranted"), dict(ROW, claim=dict(ROW["claim"], supporting_eids=["b2"]))):
                source.write_text(json.dumps(row))
                with self.assertRaisesRegex(ValueError, "fields"):
                    bl.check_inputs(source)

    def test_rejects_corpus_that_cannot_be_rendered(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "inputs.jsonl"
            corpus = Path(tmp) / "paper.json"
            source.write_text(json.dumps(dict(ROW, article_path=str(corpus))))
            for paper, error in (
                (dict(PAPER, title=None), "missing paper title"),
                (dict(PAPER, blocks=["invalid"]), "Invalid or duplicate bid"),
                (dict(PAPER, blocks=[dict(PAPER["blocks"][0], label=123)]), "invalid block label"),
            ):
                with self.subTest(error=error):
                    corpus.write_text(json.dumps(paper))
                    with self.assertRaisesRegex(ValueError, error):
                        bl.check_inputs(source)

    def test_check_inputs_uses_shared_loader_once_per_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inputs.jsonl"
            rows = [
                dict(ROW, article_path=str(Path(tmp) / "paper.json")),
                dict(ROW, instance_id="test_02", article_path=str(Path(tmp) / "paper.json")),
            ]
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            loader = Mock(return_value=PAPER)
            self.assertEqual(bl.check_inputs(path, paper_loader=loader), [(row, PAPER) for row in rows])
            loader.assert_called_once_with(Path(rows[0]["article_path"]).resolve(), "test")

    def test_invalid_predictions(self):
        for changes in ({"confidence": True}, {"confidence": 2}, {"issue_tags": ["new"]},
                        {"verdict": "maybe"}, {"predicted_eids": ["b1"]}, {"predicted_eids": ["b2","b2"]},
                        {"instance_id": "another"}, {"rationale_short": ""}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bl.prediction(json.dumps(dict(PRED, **changes)), "test_01", {"b2"})
        self.assertEqual(bl.prediction(json.dumps(PRED), "test_01", {"b2"}), PRED)

    def test_normalizes_unambiguous_model_formatting(self):
        desired = dict(PRED, predicted_eids=["b002", "b252"])
        presented = dict(desired, predicted_eids=["test_02", "b0252"])
        raw = json.dumps(presented, indent=2).replace('"The table reports 80."', "The table reports 80.")
        self.assertEqual(bl.prediction(raw, "test_01", {"b002", "b252"}), desired)
        for allowed in ({"b002"}, {"b002", "b252", "b000252"}):
            with self.assertRaisesRegex(ValueError, "predicted_eids"):
                bl.prediction(raw, "test_01", allowed)
        with self.assertRaises(json.JSONDecodeError):
            bl.prediction(raw.replace("80.\n}", "80.\n}\nextra"), "test_01", {"b002", "b252"})

    def test_publication_resume_and_invalid_raw(self):
        cases = [(ROW, PAPER)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(bl, "Qwen") as backend:
            root = Path(tmp)
            model = backend.return_value
            model.tokenizer, model.info = Tokenizer(), {"model": "synthetic"}
            model.generate.return_value = (json.dumps(PRED), [1, 2])
            args = SimpleNamespace(input=root / "input", output=root / "results.jsonl",
                                   log_dir=root / "log", context=4000, max_new_tokens=128,
                                   resume_from=None)
            args.input.write_text(json.dumps(ROW))
            bl.run(args, cases)
            bl.run(args, cases)
            self.assertEqual(model.generate.call_count, 1)
            self.assertEqual(json.loads(args.output.read_text()), PRED)
            self.assertEqual(json.loads((args.log_dir / "test_01.response.json").read_text())["llm_calls"], 1)
            args.resume_from = args.log_dir
            args.log_dir = root / "continued"
            args.output = root / "continued.jsonl"
            bl.run(args, cases)
            self.assertEqual(model.generate.call_count, 1)
            self.assertEqual(json.loads(args.output.read_text()), PRED)
            args.context += 1
            with self.assertRaisesRegex(ValueError, "different settings"):
                bl.run(args, cases)
            args.resume_from = None
            with self.assertRaisesRegex(ValueError, "different content"):
                bl.run(args, cases)
            args.log_dir, args.output = root / "bad", root / "bad.jsonl"
            model.generate.return_value = ("invalid", [9])
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "invalid raw"):
                    bl.run(args, cases)
            self.assertFalse(args.output.exists())
            self.assertEqual(model.generate.call_count, 2)
            log = json.loads((args.log_dir / "test_01.response.json").read_text())
            self.assertEqual(log["raw_text"], "invalid")

if __name__ == "__main__":
    unittest.main()
