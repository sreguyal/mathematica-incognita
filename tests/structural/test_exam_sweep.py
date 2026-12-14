from dataclasses import replace
import json
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from equational.questions.exam_serialization import read_exam_bank, write_exam_bank
from equational.theories.exam_sweep import generate_and_screen
from equational.theories.records import Theory, theory_record
from equational.syntax.identities import parse_identity
from tests.structural.test_structural import FakeClient, fixture


def diagnostic(theory, admitted):
    return {"theory": theory_record(theory), "admitted": admitted,
            "counts": {}, "shortfalls": {}}


class ExamSweepTests(unittest.TestCase):
    def test_screens_before_generation_finishes_and_preserves_qualifying_exams(self):
        eligible = fixture()
        short = replace(fixture(True), questions=fixture(True).questions[:5])
        rejected = Theory("rejected", (parse_identity("x*y=y*x"),))
        exams = (eligible, short)
        diagnostics = [diagnostic(e.theory, True) for e in exams] + [diagnostic(rejected, False)]
        client = FakeClient(exams)
        module = "equational.theories.exam_sweep."
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, config = root / "theories.json", root / "config.yaml"
            source.write_text("{}")
            config.write_text("{}")
            output = root / "sweep"
            test = self
            complete = client.complete

            def answer(request, **kwargs):
                test.assertFalse((output / "bank" / "bank.json").exists())
                return complete(request, **kwargs)

            client.complete = answer

            class Generator:
                pid = 123456789

                def __init__(self, command, **kwargs):
                    self.done = False
                    self.checkpoints = output / "bank-checkpoints"
                    write_exam_bank(self.checkpoints / eligible.theory.id, (eligible,),
                                    diagnostics=diagnostics[:1])

                def poll(self):
                    # The producer finishes only after the first exam has
                    # actually been screened, proving the stages overlap.
                    first_report = output / "screens" / eligible.theory.id / "selected-bank.json"
                    if not self.done and first_report.exists():
                        self.done = True
                        write_exam_bank(self.checkpoints / short.theory.id, (short,),
                                        diagnostics=diagnostics[1:2])
                        write_exam_bank(self.checkpoints / rejected.id, (), diagnostics=diagnostics[2:])
                        write_exam_bank(output / "bank", exams, diagnostics=diagnostics,
                                        source={"fixture": "original"})
                    return 0 if self.done else None

            with patch(module + "subprocess.Popen", Generator), patch(module + "sleep"):
                report = generate_and_screen(source, output=output, config=config,
                                             minimum_questions=6, client=client)
            selected, bank = read_exam_bank(output / "selected-bank.json")
            _, original = read_exam_bank(output / "bank")
            self.assertEqual(report["status"], "completed")
            self.assertEqual(selected, (eligible,))
            self.assertEqual(len(client.calls), 6)
            self.assertEqual({r["status"] for r in report["rows"]},
                             {"completed", "too_few_questions", "generation_rejected"})
            self.assertEqual(bank["exams"], original["exams"][:1])
            self.assertEqual(bank["source"], original["source"])
            self.assertEqual(bank["difficulty_screen"]["source_bank_id"], original["bank_id"])

    def test_generation_failure_is_reported_without_waiting_forever(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, config = root / "theories.json", root / "config.yaml"
            source.write_text("{}")
            config.write_text("{}")
            with patch("equational.theories.exam_sweep.subprocess.Popen") as popen:
                popen.return_value.pid = 123456789
                popen.return_value.poll.return_value = 1
                with self.assertRaisesRegex(RuntimeError, "exited with code 1"):
                    generate_and_screen(source, output=root / "sweep", config=config, client=FakeClient())
            report = json.loads((root / "sweep" / "summary.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertFalse((root / "sweep" / "selected-bank.json").exists())

    def test_screen_failure_stops_generation_but_keeps_checkpoint(self):
        exam = fixture()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, config = root / "theories.json", root / "config.yaml"
            source.write_text("{}")
            config.write_text("{}")
            output = root / "sweep"

            def start(command, **kwargs):
                write_exam_bank(output / "bank-checkpoints" / exam.theory.id, (exam,),
                                diagnostics=(diagnostic(exam.theory, True),))
                return process

            module = "equational.theories.exam_sweep."
            process = Mock(pid=123456789)
            process.poll.return_value = None
            with patch(module + "subprocess.Popen", side_effect=start), \
                 patch(module + "screen_exam_bank", side_effect=RuntimeError("screen failed")), \
                 patch(module + "os.killpg") as kill:
                with self.assertRaisesRegex(RuntimeError, "screen failed"):
                    generate_and_screen(source, output=output, config=config, client=FakeClient())
            kill.assert_called_once_with(process.pid, signal.SIGTERM)
            self.assertEqual(read_exam_bank(output / "bank-checkpoints" / exam.theory.id)[0], (exam,))
            self.assertEqual(json.loads((output / "summary.json").read_text())["status"], "failed")
