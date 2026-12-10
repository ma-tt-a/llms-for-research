import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import run_agent
from llms_for_research.validation import validate_prediction


class AgentValidationTests(unittest.TestCase):
    def setUp(self):
        self.input_path = Path("data/kirill/agent_smoke.jsonl")
        self.record = json.loads(self.input_path.read_text())
        self.paper = run_agent.load_paper(self.record["article_path"], self.record["paper_id"])
        self.prediction = run_agent.read_records(Path("data/submission/agent_raw.jsonl"))[self.record["instance_id"]]

    def test_prediction_fields_and_article_scope(self):
        self.assertIs(validate_prediction(self.prediction, self.paper), self.prediction)
        for updates in ({"predicted_eids": ["unknown"]}, {"issue_tags": ["other", "other"]},
                        {"confidence": True}, {"confidence": float("nan")}, {"verdict": "unknown"},
                        {"instance_id": "different"}, {"extra": None}, {"rationale_short": ""}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                validate_prediction({**self.prediction, **updates}, self.paper,
                                    expected_instance_id=self.record["instance_id"])

    def test_reject_then_resume(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            output = Path(tmp) / "answer.jsonl"
            logs = Path(tmp) / "logs"
            invalid = dict(self.prediction, predicted_eids=["unknown"])
            with patch.object(run_agent, "predict", side_effect=[invalid, self.prediction]) as mock:
                self.assertEqual(run_agent.run(self.input_path, output, logs), 1)
                self.assertFalse(output.exists())
                self.assertEqual(run_agent.run(self.input_path, output, logs), 0)
                self.assertEqual(run_agent.run(self.input_path, output, logs), 0)
                self.assertEqual(mock.call_count, 2)
                output.write_text(json.dumps(invalid) + "\n")
                with self.assertRaisesRegex(ValueError, "predicted_eids"):
                    run_agent.run(self.input_path, output, logs)
            traces = [json.loads(s) for s in (logs / output.name).read_text().splitlines()]
            self.assertIn("error", traces[0])
            self.assertEqual(traces[1]["prediction"], self.prediction)
