from importlib import import_module
import gzip
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest
from unittest.mock import patch


class UsefulnessJudgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts = Path(__file__).resolve().parents[2] / "scripts" / "paper"
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            cls.runner = import_module("judge_query_usefulness")

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.packets = {key: {"case_id": key, "prior_calls": []} for key in ("Q00001", "Q00002")}
        self.settings = {"model": "test-judge", "reasoning": "high"}
        self.attempt_settings = {**self.settings, "codex_version": "stub 1", "timeout_seconds": 5}

    def review(self, case_id):
        return dict(case_id=case_id, label="tentative probe",
                    interpretation="Tests an identity.", motivation="Checks a possible consequence.",
                    consequences="Constrains the operation.", justification="The idea is speculative.",
                    quote=None, prior_positions=[])

    def test_batches_split_when_a_transcript_repeats(self):
        packets = [{"case_id": f"Q{i:05d}"} for i in range(1, 5)]
        packets_with_sessions = zip(packets, ["first", "second", "first", "second"], strict=True)

        self.assertEqual(list(self.runner.batches(packets_with_sessions, 10)), [packets[:2], packets[2:]])

    def test_resume_recovers_saved_responses_before_starting_cli(self):
        self.runner.write_json(self.root / "judge-settings.json", self.settings)
        legacy = self.root / "attempts" / "0001-legacy.json"
        self.runner.write_json(legacy, {
            "case_ids": ["Q00001"], "returncode": 0, "codex_version": "stub 0",
            "stdout": json.dumps([self.review("Q00001")]),
        })
        interrupted = self.root / "attempts" / "0001-interrupted"
        self.runner.write_json(interrupted / "attempt.json", {
            "case_ids": ["Q00002"], "status": "running", "settings": self.attempt_settings,
        })
        self.runner.write_json(interrupted / "final.json", {"judgments": [self.review("Q00002")]})
        export = self.root / "export"
        plan = {"cases": {key: {} for key in self.packets}, "rubric_sha256": "test-rubric",
                "batches": {"0001": self.runner.digest(list(self.packets.values()))},
                "seed": 7, "results_dir": str(export)}
        jobs = [("0001", self.packets)]

        with patch.object(self.runner.shutil, "which", side_effect=AssertionError("CLI should not run")):
            self.runner.judge(self.root, plan, "<<packet>>", jobs,
                              self.settings["model"], self.settings["reasoning"], workers=1)

        result = self.root / self.runner.STUDY / "judgments.jsonl"
        rows = [json.loads(line) for line in result.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["decision"] for row in rows], [self.review(key) for key in self.packets])
        self.assertEqual(rows[0]["judge_attempt"], {
            "path": "attempts/0001-legacy.json", "settings": {**self.settings, "codex_version": "stub 0"},
            "case_ids": ["Q00001"],
        })
        self.assertEqual(rows[1]["judge_attempt"], {
            "path": "attempts/0001-interrupted/attempt.json", "settings": self.attempt_settings,
            "case_ids": ["Q00002"],
        })
        metadata = self.runner.read_json(export / "batch-metadata.json")
        self.assertEqual(metadata["seed"], 7)
        self.assertEqual(metadata["batches"]["0001"]["case_ids"], list(self.packets))
        self.assertEqual(gzip.decompress((export / "judgments.jsonl.gz").read_bytes()), result.read_bytes())

    def test_worker_requests_structured_output_only_for_pending_cases(self):
        path = self.root / "reviews" / "0001.json"
        self.runner.write_json(path, [self.review("Q00001")])
        saved = self.runner.saved_reviews(path, self.packets)
        stub = dedent("""
            import json
            from pathlib import Path
            import sys

            reply = json.loads(sys.argv[1])
            schema_file = Path(sys.argv[sys.argv.index("--output-schema") + 1])
            schema = json.loads(schema_file.read_text(encoding="utf-8"))
            item = schema["properties"]["judgments"]["items"]
            assert sorted(item["required"]) == sorted(reply)
            prompt = sys.stdin.read()
            assert "Q00002" in prompt and "Q00001" not in prompt
            print("Process output separate from the final response")
            final = Path(sys.argv[sys.argv.index("--output-last-message") + 1])
            final.write_text(json.dumps({"judgments": [reply]}), encoding="utf-8")
        """)
        command = [sys.executable, "-c", stub, json.dumps(self.review("Q00002"))]

        result = self.runner.judge_batch(self.root, "0001", self.packets, saved, "<<packet>>",
                                         command, os.environ.copy(), self.attempt_settings)

        self.assertEqual(result, (1, 1))
        reviews = self.runner.saved_reviews(path, self.packets)
        self.assertIsNone(reviews["Q00001"]["judge_attempt"])
        source = reviews["Q00002"]["judge_attempt"]
        self.assertEqual(source["settings"], self.attempt_settings)
        attempt_path = self.root / source["path"]
        self.assertEqual(self.runner.read_json(attempt_path)["case_ids"], ["Q00002"])
        self.assertTrue(attempt_path.with_name("stdout.txt").is_file())

    def test_worker_timeout_leaves_cases_pending_and_records_attempt(self):
        settings = {**self.attempt_settings, "timeout_seconds": .1}
        result = self.runner.judge_batch(self.root, "0001", self.packets, {}, "<<packet>>",
                                         [sys.executable, "-c", "import time; time.sleep(30)"],
                                         os.environ.copy(), settings)

        self.assertEqual(result, (0, 2))
        attempt_path, = (self.root / "attempts").glob("*/attempt.json")
        attempt = self.runner.read_json(attempt_path)
        self.assertEqual(attempt["status"], "timed_out")
        self.assertIsNone(attempt["returncode"])
        self.assertEqual(attempt["settings"], settings)
        self.assertEqual(self.runner.reconcile_reviews(self.root, "0001", self.packets, self.settings), {})
