import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


class PaperExamDataTests(unittest.TestCase):
    def test_export_checks_hashes_and_rejects_inconsistent_predictions(self):
        scripts = Path(__file__).resolve().parents[2] / "scripts" / "paper"
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            from exam_data import ExamData

        trial = dict(trial_id="trial", questions=1, completion_cap=10, condition="baseline",
                     guide_author="", receiver="receiver", theory_id="theory", theory="Theory",
                     repetition=0, guide_id="")
        prediction = dict(trial_id="trial", question_id="question", correct=1, status="valid",
                          truth="follows", prediction="follows", completion_tokens=10)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "future-utility").mkdir()
            manifest = {"results": {"figure-2": {"trial_ids": ["trial"], "exam_trials": 1, "predictions": 1}},
                        "file_checksums": {}}

            def save_table(filename, row):
                relative_path = f"future-utility/{filename}"
                path = root / relative_path
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerow(row)
                manifest["file_checksums"][relative_path] = {"sha256": sha256(path.read_bytes()).hexdigest()}
                (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            save_table("trials.csv", trial)
            save_table("predictions.csv", prediction)
            answer, = ExamData(root).runs("figure-2")[0].answers
            self.assertTrue(answer.correct)
            self.assertEqual(answer.completion_tokens, 10)

            with (root / "future-utility/predictions.csv").open("a", encoding="utf-8") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch for future-utility/predictions.csv"):
                ExamData(root)

            for fields, error in (
                ({"correct": 0}, "Stored correctness disagrees"),
                ({"completion_tokens": -1}, "Completion token count outside"),
                ({"completion_tokens": 11}, "Completion token count outside"),
            ):
                with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, error):
                    save_table("predictions.csv", {**prediction, **fields})
                    ExamData(root).runs("figure-2")
