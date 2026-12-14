import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from equational.commands import run_exam_writing
from equational.questions.exam_serialization import read_exam_bank
from equational.theories.records import theory_record
from tests.structural.test_structural import fixture


class ExamCheckpointTests(unittest.TestCase):
    def test_completed_exam_survives_interruption_before_combined_bank(self):
        exam = fixture()
        diagnostic = {"theory": theory_record(exam.theory), "admitted": True,
                      "counts": {}, "shortfalls": {}}

        def interrupted_generation(theories, *, on_theory_complete, **kwargs):
            on_theory_complete(exam, diagnostic)
            raise KeyboardInterrupt

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.yaml").write_text("questions:\n  per_subject: 10\n")
            (root / "theories.json").write_text(json.dumps({"theories": [theory_record(exam.theory)]}))
            with patch("equational.questions.exam_generation.build_exam_bank", interrupted_generation):
                with self.assertRaises(KeyboardInterrupt):
                    run_exam_writing(root / "config.yaml", input_path=root / "theories.json",
                                     output_directory=root / "bank")
            saved, _ = read_exam_bank(root / "bank-checkpoints" / exam.theory.id)
            self.assertEqual(saved, (exam,))
            self.assertFalse((root / "bank").exists())
            self.assertFalse((root / "bank-checkpoints" / "complete.json").exists())
