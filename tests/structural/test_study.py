import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from equational.experiments_utility.study import initialize, add_theories, advance
from equational.persistence import write_json
from equational.questions.exam_serialization import write_exam_bank, read_exam_bank
from tests.structural.test_structural import fixture


class StudyTests(unittest.TestCase):
    def prepare(self, root, answer_mode="standard"):
        config = root / "config.yaml"
        policy = {"max_tokens": 1000, "concurrency": 2}
        config.write_text(yaml.safe_dump({"answer_mode": answer_mode,
            "explorers": {"test/a": policy, "test/b": policy},
            "receivers": {"test/a": policy, "test/b": policy},
            "protocol": {"repetitions": 1, "plots": False}}))
        study, screen = root / "study", root / "screen"
        initialize(study, config)
        for exam in (fixture(), fixture(True)):
            path = write_exam_bank(screen / "screens" / exam.theory.id, (exam,))
            path.rename(path.parent / "selected-bank.json")
        return study, screen

    def test_add_is_idempotent_and_missing_theories_do_not_change_registration(self):
        with TemporaryDirectory() as directory:
            study, screen = self.prepare(Path(directory))
            self.assertEqual(add_theories(study, screen, ["first"]), 1)
            saved = (study / "theories/first/bank.json").read_bytes()
            self.assertEqual(add_theories(study, screen, ["first"]), 0)
            self.assertEqual((study / "theories/first/bank.json").read_bytes(), saved)
            with self.assertRaisesRegex(ValueError, "No qualifying"):
                add_theories(study, screen, ["second", "missing"])
            self.assertEqual(len(json.loads((study / "study.json").read_text())["theories"]), 1)
            self.assertEqual(read_exam_bank(study / "theories/first/bank.json")[0], (fixture(),))

    def test_parallel_models_discover_added_theory_without_repeating_completed_runs(self):
        with TemporaryDirectory() as directory:
            study, screen = self.prepare(Path(directory))
            add_theories(study, screen, ["first"])
            active, starts, added = set(), [], []
            test = self

            class Process:
                pid = 999999999
                def __init__(self, args, **kwargs):
                    self.run = Path(args[args.index("--output") + 1])
                    self.model = self.run.name
                    test.assertNotIn(self.model, active)
                    active.add(self.model)
                    starts.append((self.run.parent.name, self.model))
                    test.assertNotIn("--resume", args)
                    self.done = False
                    self.run.mkdir()
                    write_json(self.run / "checkpoint.json", {})
                    write_json(self.run / "run.json", {"status": "running", "predictions": []})

                def poll(self):
                    if not self.done:
                        if not added:
                            test.assertEqual(len(starts), 2)
                            add_theories(study, screen, ["second"])
                            added.append(True)
                        active.remove(self.model)
                        self.done = True
                        write_json(self.run / "run.json", {"status": "completed", "predictions": []})
                        (self.run / "report.md").write_text("done")
                    return 0

                def wait(self, timeout=None):
                    return self.poll()

            module = "equational.experiments_utility.study."
            with patch(module + "subprocess.Popen", Process), patch(module + "sleep"):
                self.assertEqual(advance(study), 0)
                self.assertEqual(advance(study, resume=True), 0)
            self.assertEqual(len(starts), 4)
            self.assertEqual({name for name, _ in starts}, {"first", "second"})
            self.assertTrue((study / "summary.csv").exists())

    def test_batch_waiters_allow_later_theories_without_overlapping_preparation(self):
        with TemporaryDirectory() as directory:
            study, screen = self.prepare(Path(directory), answer_mode="batch")
            add_theories(study, screen, ["first", "second"])
            preparing, starts = set(), []
            test = self

            class Process:
                pid = 999999999

                def __init__(self, args, **kwargs):
                    self.run = Path(args[args.index("--output") + 1])
                    self.model = self.run.name
                    test.assertNotIn(self.model, preparing)
                    test.assertIn("--watch", args)
                    preparing.add(self.model)
                    starts.append((self.run.parent.name, self.model))
                    self.polls = 0
                    self.run.mkdir()
                    write_json(self.run / "checkpoint.json", {})
                    write_json(self.run / "run.json", {"status": "running", "predictions": []})

                def poll(self):
                    self.polls += 1
                    if self.polls == 1:
                        return None  # Still preparing: must retain the model slot.
                    if self.polls == 2:
                        preparing.remove(self.model)
                        write_json(self.run / "run.json", {"status": "waiting_for_batches", "predictions": []})
                        return None
                    test.assertLess(self.polls, 10, "Later theories blocked behind pending batches")
                    if len(starts) < 4:
                        return None
                    write_json(self.run / "run.json", {"status": "completed", "predictions": []})
                    (self.run / "report.md").write_text("done")
                    return 0

                def wait(self, timeout=None):
                    return self.poll()

            module = "equational.experiments_utility.study."
            with patch(module + "subprocess.Popen", Process), patch(module + "sleep"):
                self.assertEqual(advance(study), 0)
                self.assertEqual(advance(study, resume=True), 0)
            self.assertEqual(len(starts), 4)
            self.assertEqual(set(starts), {(theory, model) for theory in ("first", "second")
                                         for model in ("test--a", "test--b")})

    def test_unfinished_runs_require_explicit_resume_and_changed_settings_are_rejected(self):
        with TemporaryDirectory() as directory:
            study, screen = self.prepare(Path(directory))
            add_theories(study, screen, ["first"])
            for slug in ("test--a", "test--b"):
                run = study / "theories/first" / slug
                run.mkdir()
                write_json(run / "checkpoint.json", {})
                write_json(run / "run.json", {"status": "unresolved", "predictions": []})
            with patch("equational.experiments_utility.study.subprocess.Popen") as launch:
                self.assertEqual(advance(study), 1)
                launch.assert_not_called()
            p = study / "configs/test--a.yaml"
            config = yaml.safe_load(p.read_text())
            config["answer_mode"] = "batch"
            p.write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                advance(study, resume=True)
