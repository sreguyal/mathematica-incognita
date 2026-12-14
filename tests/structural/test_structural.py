from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, replace
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import yaml

from equational.exploration.artifacts import write_exploration_artifact
from equational.inference.openrouter import OpenRouterCompletion, OpenRouterError
from equational.inference.openrouter import OpenRouterUsage
from equational.inference.records import RequestKind
from equational.questions.exam_serialization import read_exam_bank
from equational.questions.exam_serialization import write_exam_bank
from equational.certification.certifier import CertificationSettings
from equational.certification.certifier import Certifier
from equational.theories.characterization import characterize_corpus
from equational.exploration.guides import Guide
from equational.inference.policy import ModelPolicy
from equational.inference.tokens import count_tokens
from equational.experiments_utility.config import Protocol
from equational.exploration.settings import ExplorationSettings
from equational.evaluation.prompts import answer_prompt
from equational.experiments_utility.design import experiment_plan
from equational.exploration.session import explore
from equational.exploration.guides import imported_guide
from equational.experiments_utility.structural import run_experiment
from equational.questions.writing_utils.structural_library import X, Y, op
from equational.questions.question_objects import Candidate
from equational.questions.question_objects import Definition
from equational.questions.exam import Exam
from equational.questions.question_objects import Question
from equational.theories.records import Theory
from equational.syntax.axioms import axioms
from equational.persistence import digest
from equational.prompt_templates import render_prompt
from equational.syntax.identities import parse_identity
from equational.certification.evidence import replayable
from equational.inference.json_response import json_response
from equational.evaluation.answers import prediction


SETTINGS = CertificationSettings(proof_seconds=.1, solver_timeout_ms=200, max_carrier_size=3)


@lru_cache(None)
def fixture(second=False):
    laws = (parse_identity("x*x=x"),)
    if second:
        laws += (parse_identity("(x*y)*y=x*y"),)
    theory = Theory("second" if second else "first", laws)
    u = lambda x: ("op", "u", x)
    definition = (Definition("u", ("x",), op(X, X)),)
    h = (parse_identity("x*y=y*x"),)
    qs = (
        Candidate("basic", "a", "SECRET_TEMPLATE", parse_identity("x*(y*y)=x*y")),
        Candidate("basic", "b", "commutativity", parse_identity("x*y=y*x")),
        Candidate("derived_structure", "u", "idempotent_map", ("eq", u(u(X)), u(X)), definition,
                  category_tag="operation_laws"),
        Candidate("derived_structure", "u", "constant_map", ("eq", u(X), u(Y)), definition,
                  category_tag="operation_laws"),
        Candidate("assumptions", "c", "absorption", parse_identity("x*(y*y)=y*x"), assumptions=h),
        Candidate("assumptions", "d", "associativity", parse_identity("(x*y)*z=x*(y*z)"), assumptions=h),
    )
    checker = Certifier(SETTINGS)
    return Exam(
        theory,
        tuple(Question(c, checker.check(c.premises(theory), c.expanded)) for c in qs),
        ("basic", "derived_structure", "assumptions"),
    )


class FakeClient:
    def __init__(self, exams=(), *, malformed=False, notes="A compact guide to idempotent maps.", check_count=2):
        self.exams, self.calls = exams, []
        self.malformed, self.notes = malformed, notes
        self.check_count = check_count

    def complete(self, request, *, model, reasoning=None, on_response=None):
        self.calls.append((model, request, reasoning))
        message, finish = None, "stop"
        if request.kind is RequestKind.CHEATSHEET:
            count = sum(m["role"] == "tool" for m in request.messages)
            if request.tool_choice == "auto" and count < self.check_count:
                content, finish = "", "tool_calls"
                equation = "(x*x)*y=x*y" if count == 0 else "x*y=y*x"
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": f"check-{count}", "type": "function", "function": {
                        "name": "check_entailment", "arguments": json.dumps({"conclusion": equation})}}],
                    "reasoning_details": [{"type": "reasoning.encrypted", "data": "opaque-test-block"}]}
            else:
                content = self.notes
        elif self.malformed:
            content = "Probably yes."
        else:
            matches = [q for e in self.exams for q in e.questions if request.prompt.endswith("\n\nQuestion:\n" + q.candidate.text)]
            if not matches:
                raise AssertionError("unknown question")
            answer = matches[0].answer if request.kind is RequestKind.ASSISTED_ANSWER else "follows"
            content = json.dumps({"answer": answer})
        if on_response:
            on_response({"id": "mock", "content": content})
        return OpenRouterCompletion(request, model, model, "mock", content, finish, "mock",
                                    OpenRouterUsage(prompt_tokens=10, completion_tokens=5, reasoning_tokens=2, total_tokens=15, cost=.01),
                                    assistant_message=message)


class MathematicalTests(unittest.TestCase):
    def test_parser_rejects_code_and_accepts_nonregular_claims(self):
        self.assertEqual(parse_identity("x*x=y*y"), ("eq", op(X, X), op(Y, Y)))
        for text in ("__import__('os')=x", "x+y=y+x", "x[0]=x", "x=y=z", "x**2=x", "1=x"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_identity(text)

    def test_definition_expansion_is_simultaneous(self):
        p = lambda a, b: ("op", "p", a, b)
        definition = Definition("p", ("x", "y"), op(X, op(X, Y)))
        c = Candidate("derived_structure", "p", "test", ("eq", p(Y, X), p(X, Y)), (definition,),
                      category_tag="operation_laws")
        self.assertEqual(c.expanded, parse_identity("y*(y*x)=x*(x*y)"))
        self.assertIn("p(y, x)", c.text)
        with self.assertRaises(ValueError):
            Definition("p", ("x",), op(X, Y))

    def test_assumptions_are_part_of_query_identity_and_evidence(self):
        e = fixture()
        q = e.questions[0]
        conditional = replace(q.candidate, family="assumptions", assumptions=(parse_identity("x*y=y*x"),))
        self.assertNotEqual(q.candidate.id_for(e.theory), conditional.id_for(e.theory))
        with self.assertRaises(ValueError):
            Exam(e.theory, (Question(conditional, q.evidence),))
        with self.assertRaises(ValueError):
            Question(replace(e.questions[2].candidate, definitions=(Definition("u", ("x",), X),)), e.questions[2].evidence)

    def test_certified_countermodels_and_proofs(self):
        e = fixture()
        self.assertEqual([q.answer for q in e.questions], ["follows", "does_not_follow"]*3)
        self.assertTrue(all(replayable(q.evidence) for q in e.questions[::2]))
        checker = Certifier(SETTINGS)
        conditional = e.questions[4]
        self.assertEqual(checker.check(axioms(conditional.candidate.assumptions, "H"), conditional.candidate.expanded).status, "refuted")

    def test_checker_limits_model_supplied_equations_before_search(self):
        with patch("equational.certification.certifier.check_entailment") as solver:
            with self.assertRaisesRegex(ValueError, "four variables"):
                Certifier(SETTINGS).check(fixture().theory.axioms, parse_identity("((a*b)*c)*(d*e)=a"))
        solver.assert_not_called()

    def test_bank_reader_replays_certificates_even_with_recomputed_hash(self):
        e = fixture()
        with TemporaryDirectory() as directory:
            path = write_exam_bank(Path(directory)/"bank", (e,))
            self.assertEqual(read_exam_bank(path)[0], (e,))
            raw = json.loads(path.read_text())
            raw["exams"][0]["questions"][1]["evidence"]["countermodel"] = [[0, 0], [0, 0]]
            raw["bank_id"] = digest({k: v for k, v in raw.items() if k != "bank_id"})
            path.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):
                read_exam_bank(path)

    def test_public_exports_do_not_contain_private_evidence(self):
        with TemporaryDirectory() as directory:
            path = write_exam_bank(Path(directory)/"bank", (fixture(),))
            for public in (path.parent/"public").rglob("*"):
                if public.is_file():
                    text = public.read_text()
                    for private in ("SECRET_TEMPLATE", "countermodel", "proof", "follows", "backend"):
                        self.assertNotIn(private, text)

    def test_theory_only_family_characterization(self):
        # Neither input needs a target, its minimality, or a rewrite-distance audit.
        theories = (Theory("comm", (parse_identity("x*y=y*x"),)),
                    Theory("comm_idem", (parse_identity("x*y=y*x"), parse_identity("x*x=x"))))
        result = characterize_corpus(theories, checker=Certifier(SETTINGS))
        directions = result["family"]["relations"][0]
        self.assertEqual({directions["left_entails_right"]["status"], directions["right_entails_left"]["status"]}, {"proved", "refuted"})


class ProtocolTests(unittest.TestCase):
    def test_run_records_guides_before_receivers_and_retains_them_if_interrupted(self):
        exam = fixture()
        supplied = Guide("saved", exam.theory.id, 0, "Imported notes.", condition="existing")
        with TemporaryDirectory() as directory:
            root = Path(directory)/"run"

            def interrupted(*args, **kwargs):
                from equational.evaluation.receiver import evaluate_question
                guide = args[2]
                if guide is None or guide.author == "saved":
                    return evaluate_question(*args, **kwargs)
                record = json.loads((root/"run.json").read_text())
                self.assertIn(record["status"], ("running", "failed"))
                self.assertEqual(len(record["guides"]), 2)
                saved = next(g for g in record["guides"] if g["author"] == supplied.author)
                self.assertEqual(saved["notes"], supplied.notes)
                self.assertEqual(saved["source"]["cutoff"]["original_guide_id"], supplied.id)
                self.assertFalse(saved["source"]["cutoff"]["truncated"])
                for row in record["guides"]:
                    self.assertEqual(row["id"], digest({k: v for k, v in row.items() if k != "id"}))
                self.assertFalse((root/"guides").exists())
                raise RuntimeError("interrupted receiver")

            with patch("equational.experiments_utility.structural.evaluate_question", side_effect=interrupted), \
                    self.assertRaisesRegex(RuntimeError, "interrupted receiver"):
                run_experiment((exam,), explorers={"explorer": ModelPolicy()}, receivers={"receiver": ModelPolicy(concurrency=1)},
                               guides=(supplied,), protocol=Protocol(guide_pairing="all", plots=False, repetitions=1), client=FakeClient((exam,), check_count=0),
                               output=root, bank_id="bank")
            self.assertEqual(len(json.loads((root/"run.json").read_text())["guides"]), 2)

    def test_interrupt_while_waiting_cancels_queued_answers(self):
        exam = fixture()
        started, released = Event(), Event()
        client = FakeClient((exam,))
        complete = client.complete

        def hold_first_answer(*args, **kwargs):
            if not started.is_set():
                started.set()
                released.wait()
            return complete(*args, **kwargs)

        class Pool(ThreadPoolExecutor):
            def shutdown(self, wait=True, *, cancel_futures=False):
                super().shutdown(wait=False, cancel_futures=cancel_futures)
                released.set()
                if wait:
                    super().shutdown(wait=True)

        def interrupt_wait(futures):
            if futures:
                self.assertTrue(started.wait(timeout=5))
                raise KeyboardInterrupt
            return iter(())

        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            settings = dict(explorers={}, receivers={"receiver": ModelPolicy(concurrency=1)},
                            protocol=Protocol(plots=False, repetitions=1), output=root,
                            bank_id="bank", client=client)
            runner = "equational.experiments_utility.structural"
            with patch.object(client, "complete", side_effect=hold_first_answer), \
                    patch(f"{runner}.ThreadPoolExecutor", Pool), \
                    patch(f"{runner}.as_completed", side_effect=interrupt_wait), \
                    self.assertRaises(KeyboardInterrupt):
                run_experiment((exam,), **settings)
            self.assertEqual(len(client.calls), 1)
            self.assertEqual(json.loads((root / "run.json").read_text())["status"], "interrupted")

            run_experiment((exam,), resume=True, **settings)
            self.assertEqual(len(client.calls), len(exam.questions))
            self.assertEqual(json.loads((root / "run.json").read_text())["status"], "completed")

    def test_cli_passes_absolute_default_config_paths(self):
        from equational.cli import main
        for command, runner, filename in (
            ("write-exams", "run_exam_writing", "structural-exams.yaml"),
            ("explore-eval", "run_explore_evaluation", "structural-eval.yaml"),
        ):
            with self.subTest(command=command), patch(f"equational.cli.{runner}") as run, patch("builtins.print"):
                main([command, "--input", "fixture.json"])
                config = run.call_args.args[0]
                self.assertTrue(config.is_absolute())
                self.assertTrue(config.is_file())
                self.assertEqual(config.name, filename)

    def test_cli_writes_structural_bank_and_dry_run_never_creates_client(self):
        from equational.cli import main
        e = fixture()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            theory_path = root/"theories.json"
            theory_path.write_text(json.dumps({"theories": [asdict(e.theory)]}))
            config = root/"bank-config.yaml"
            config.write_text(yaml.safe_dump({"questions": {
                "per_subject": 2, "max_per_assumption_valuation": 1}, "certification": asdict(SETTINGS)}))
            # Transport/CLI fixture intentionally includes questions excluded by
            # the quality screen; mathematical selection is tested separately.
            with patch("equational.questions.exam_generation.build_exam_bank", return_value=((e,), [])) as build, patch("builtins.print"):
                main(["write-exams", "--input", str(theory_path), "--config", str(config), "--output", str(root/"bank")])
            self.assertEqual(build.call_args.kwargs["settings"].max_per_assumption_valuation, 1)
            exams, record = read_exam_bank(root/"bank")
            self.assertEqual(len(exams[0].questions), 6)
            self.assertEqual(record["settings"]["max_per_assumption_valuation"], 1)
            config.write_text(yaml.safe_dump({"explorers": {}, "receivers": {"receiver": {"max_tokens": 12000}}}))
            with patch("equational.experiments_utility.structural.OpenRouterClient.from_env") as create, patch("builtins.print") as printed:
                main(["explore-eval", "--input", str(root/"bank"), "--config", str(config), "--dry-run"])
            create.assert_not_called()
            plan = json.loads(printed.call_args.args[0])
            self.assertEqual(plan["max_total_calls_before_retries"], 18)
            client = FakeClient((e,))
            with patch("equational.experiments_utility.structural.OpenRouterClient.from_env", return_value=client), patch("builtins.print"):
                main(["explore-eval", "--input", str(root/"bank"), "--config", str(config), "--output", str(root/"evaluation")])
            self.assertEqual(len(client.calls), 18)
            self.assertEqual(json.loads((root/"evaluation"/"run.json").read_text())["status"], "completed")
            self.assertIn("| receiver | 50.0% |", (root/"evaluation"/"report.md").read_text())
            with (root/"evaluation"/"plots"/"bootstrap-intervals.csv").open() as stream:
                intervals = list(csv.DictReader(stream))
            self.assertEqual({row["condition"] for row in intervals}, {"baseline"})
            self.assertEqual(float(intervals[-1]["mean"]), .5)
            with patch("builtins.print"):
                main(["plot-completion", str(root/"evaluation"/"run.json"), "--output", str(root/"replot")])
            self.assertTrue((root/"replot"/"completion-curves"/"bootstrap-intervals.csv").is_file())
            self.assertFalse((root/"replot"/"heatmaps").exists())

    def test_prediction_parser_has_no_prose_judge(self):
        self.assertEqual(prediction('```json\n{"answer":"does_not_follow"}\n```'), "does_not_follow")
        for text in ('{"answer":"follows", "proof":"..."}',
                     '{"answer":"follows", "answer":"does_not_follow"}',
                     '{"answer":"follows"} Reason: ...', '{"answer":"follows"',
                     ' \n```json\n { "answer" : "follows"}\n```\nExplanation'):
            with self.subTest(text=text):
                self.assertEqual(prediction(text), 'follows')
        for text in ('Yes.', '{"answer":true}', '{"proof":"...", "answer":"follows"}',
                     'The answer is {"answer":"follows"}', '{"answer":"follows',
                     '{"answer":"follows maybe"}', '{"answer":"FOLLOWS"}', '[]'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                prediction(text)
        with self.assertRaises(ValueError):
            json_response('{"notebook":"n", "checks":[{"claim":"x=x", "assumptions":[NaN]}]}')

    def test_interactive_checks_get_feedback_and_final_guide_has_no_size_cap(self):
        theory = fixture().theory
        client = FakeClient()
        guide, calls = explore(theory, "explorer", ModelPolicy(), ExplorationSettings(checker_quota=2), client, certification=SETTINGS)
        self.assertTrue(guide.reusable)
        self.assertEqual(len(calls), 3)
        self.assertNotIn("SECRET_TEMPLATE", calls[0].request.prompt)
        for excluded in ("Broad exam families", "Return JSON", "notebook", "Investigation round", "(x*y)*y=x*(y*y)"):
            self.assertNotIn(excluded, calls[0].request.prompt)
        self.assertEqual('proved', calls[1].request.messages[-1]["content"])
        self.assertEqual('refuted_entail', calls[2].request.messages[-1]["content"])
        self.assertEqual(calls[1].request.messages[1]["reasoning_details"], calls[0].completion.assistant_message["reasoning_details"])
        self.assertEqual(len(guide.artifact.usage), 3)
        self.assertEqual(guide.artifact.origin["checks_used"], 2)
        self.assertEqual(len(calls[0].request.messages), 1)  # Later history did not mutate the first request.
        long, _ = explore(theory, "explorer", ModelPolicy(), ExplorationSettings(checker_quota=1), FakeClient(notes="g"*9000), certification=SETTINGS)
        self.assertTrue(long.reusable)
        self.assertEqual(long.notes, "g"*9000)
        self.assertEqual(long.artifact.notes, long.notes)

    def test_unexpected_parallel_calls_cannot_exceed_quota(self):
        class TooMany(FakeClient):
            def complete(self, request, **kwargs):
                result = super().complete(request, **kwargs)
                if request.tool_choice == "auto":
                    call = result.tool_calls[0]
                    return replace(result, assistant_message={**result.assistant_message,
                                   "tool_calls": [{**call, "id": str(i)} for i in range(5)]})
                return result
        e = fixture()
        with patch.object(Certifier, "check", return_value=e.questions[0].evidence) as checked:
            guide, calls = explore(e.theory, "model", ModelPolicy(), ExplorationSettings(checker_quota=1), TooMany(), certification=SETTINGS)
        self.assertEqual(checked.call_count, 1)
        self.assertTrue(guide.reusable)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[-1].request.tool_choice, "none")
        self.assertEqual(guide.artifact.origin["checker_statuses"]["quota_exhausted"], 4)
        self.assertEqual([m["content"] for m in calls[-1].request.messages if m["role"] == "tool"],
                         ["proved", "unresolved", "unresolved", "unresolved", "unresolved"])

    def test_explorer_can_finish_without_spending_its_quota(self):
        with patch.object(Certifier, "check", side_effect=AssertionError("no checks requested")):
            guide, calls = explore(fixture().theory, "model", ModelPolicy(), ExplorationSettings(checker_quota=2), FakeClient(check_count=0), certification=SETTINGS)
        self.assertEqual(len(calls), 1)
        self.assertTrue(guide.reusable)
        self.assertEqual(guide.artifact.origin["checks_used"], 0)

    def test_default_exploration_omits_checker_prompt_tools_and_solver(self):
        theory = fixture().theory
        with patch("equational.exploration.session.CheckerSession", side_effect=AssertionError("no checker")):
            guide, calls = explore(theory, "model", ModelPolicy(), ExplorationSettings(), FakeClient())
        self.assertTrue(guide.reusable)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].request.tools, ())
        self.assertIsNone(calls[0].request.tool_choice)
        for text in ("checker", "check_entailment", "check_countermodel", "quota", "tool"):
            self.assertNotIn(text, calls[0].request.prompt)
        self.assertEqual(guide.artifact.origin["checks_used"], 0)
        self.assertEqual(guide.artifact.origin["checker_quota"], 0)
        self.assertEqual(guide.artifact.origin["checker_statuses"], {})
        config = yaml.safe_load(Path("configs/phases/structural-eval.yaml").read_text())
        self.assertNotIn("checker_quota", config["protocol"])
        self.assertNotIn("certification", config)
        self.assertEqual(Protocol().compression_tokens, 500)
        self.assertEqual(Protocol().guide_max_tokens, 700)
        for limit in (0, -1, False, 1.5):
            with self.assertRaises(ValueError):
                Protocol(guide_pairing="all", plots=False, compression_tokens=limit)
            with self.assertRaises(ValueError):
                Protocol(guide_max_tokens=limit)
        for include in (0, 1, None, "false"):
            with self.assertRaises(ValueError):
                Protocol(guide_pairing="all", plots=False, include_baseline=include)

    def test_zero_quota_rejects_unrequested_tool_calls(self):
        class UnexpectedTool(FakeClient):
            def complete(self, request, **kwargs):
                result = super().complete(request, **kwargs)
                return replace(result, finish_reason="tool_calls", assistant_message={
                    "role": "assistant", "content": None, "tool_calls": [{"id": "unexpected"}]})
        guide, calls = explore(fixture().theory, "model", ModelPolicy(),
                               ExplorationSettings(checker_quota=0), UnexpectedTool())
        self.assertFalse(guide.reusable)
        self.assertEqual(len(calls), 1)
        self.assertEqual(guide.artifact.origin["checks_used"], 0)

    def test_imports_declare_missing_provenance_and_validate_artifact_theory(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"notes.md"
            path.write_text("Useful notes.")
            guide = imported_guide(fixture().theory, author="saved", path=path)
            self.assertFalse(guide.source["completion_provenance_known"])
            self.assertIsNone(guide.artifact)
            fresh, _ = explore(fixture().theory, "saved", ModelPolicy(), ExplorationSettings(checker_quota=1), FakeClient(), certification=SETTINGS)
            artifact_path = write_exploration_artifact(Path(directory)/"guide.json", fresh.artifact)
            imported = imported_guide(fixture().theory, author="saved", path=artifact_path)
            self.assertTrue(imported.source["completion_provenance_known"])
            self.assertEqual(imported.artifact, fresh.artifact)
            with self.assertRaisesRegex(ValueError, "different theory"):
                imported_guide(fixture(True).theory, author="saved", path=artifact_path)
            with self.assertRaisesRegex(ValueError, "author disagrees"):
                imported_guide(fixture().theory, author="someone-else", path=artifact_path)

    def test_missing_guide_coverage_fails_before_calls_or_output(self):
        exams = (fixture(), fixture(True))
        guide = Guide("saved", exams[0].theory.id, 0, "notes", kind="existing")
        client = FakeClient(exams)
        with TemporaryDirectory() as directory:
            output = Path(directory)/"out"
            with self.assertRaises(ValueError):
                run_experiment(exams, explorers={}, receivers={"r": ModelPolicy()}, guides=(guide,), client=client,
                               output=output, bank_id="bank")
            self.assertFalse(output.exists())
            self.assertEqual(client.calls, [])

    def test_long_imported_guides_are_accepted_unchanged(self):
        exam = fixture()
        notes = "Useful notes.\n" * 1000
        with TemporaryDirectory() as directory:
            path = Path(directory)/"notes.md"
            path.write_text(notes)
            imported = imported_guide(exam.theory, author="saved", path=path)
            self.assertEqual(imported.notes, notes)
            path.write_text("  ")
            with self.assertRaisesRegex(ValueError, "empty"):
                imported_guide(exam.theory, author="saved", path=path)
        plan = experiment_plan((exam,), {}, {"r": ModelPolicy()}, Protocol(guide_pairing="all", plots=False), (imported,))
        self.assertEqual(plan["assisted_calls"], len(exam.questions))
        self.assertIn(imported.notes, answer_prompt(exam.theory, exam.questions[0].candidate, imported.notes))

    def test_long_generated_guide_is_compressed_before_receivers(self):
        exam = fixture()
        notes = "Full model-selected summary.\n" * 1000
        compressed_notes = "Compressed account of the theory.\n" * 300
        class CompressingClient(FakeClient):
            def complete(self, request, *, model, reasoning=None, on_response=None):
                if "approximately 500 tokens" not in request.prompt:
                    return super().complete(request, model=model, reasoning=reasoning,
                                            on_response=on_response)
                self.calls.append((model, request, reasoning))
                if on_response:
                    on_response({"id": "compression", "content": compressed_notes})
                return OpenRouterCompletion(request, model, model, "compression", compressed_notes,
                    "stop", "mock", OpenRouterUsage(prompt_tokens=10, completion_tokens=5,
                    reasoning_tokens=0, total_tokens=15, cost=.01))
        client = CompressingClient((exam,), notes=notes, check_count=0)
        with TemporaryDirectory() as directory:
            report = run_experiment((exam,), explorers={"a": ModelPolicy()}, receivers={"r": ModelPolicy()},
                                    protocol=Protocol(guide_pairing="all", plots=False, repetitions=1), client=client,
                                    output=Path(directory)/"run", bank_id="b")
            run = json.loads((Path(directory)/"run/run.json").read_text())
        delivered = run['guides'][0]
        self.assertLessEqual(count_tokens(delivered['notes']), 700)
        self.assertEqual(delivered['source']['cutoff']['original_notes'], compressed_notes)
        self.assertTrue(all(p['guide_id'] in (None, delivered['id']) for p in run['predictions']))
        assisted = [request for _, request, _ in client.calls if request.kind is RequestKind.ASSISTED_ANSWER]
        compression = [request for _, request, _ in client.calls
                       if request.kind is RequestKind.CHEATSHEET and "approximately 500 tokens" in request.prompt]
        self.assertEqual(len(assisted), len(exam.questions))
        self.assertEqual(len(compression), 1)
        self.assertTrue(all(delivered['notes'] in request.prompt and compressed_notes not in request.prompt
                            and notes not in request.prompt
                            for request in assisted))
        self.assertEqual(report["compression_policy"]["target_tokens"], 500)
        self.assertEqual(report["compression_policy"]["guide_max_tokens"], 700)
        self.assertEqual(report["compression_usage"]["attempts"], 1)
        self.assertEqual(report["rows"][0]["guide_failures"], 0)

    def test_truncated_exploration_goes_directly_to_compressed_guide(self):
        exam = fixture()
        class TruncatedClient(FakeClient):
            def complete(self, request, *, model, reasoning=None, on_response=None):
                if request.kind is RequestKind.CHEATSHEET and not any(r.kind is RequestKind.CHEATSHEET for _, r, _ in self.calls):
                    self.calls.append((model, request, reasoning))
                    return OpenRouterCompletion(request, model, model, "cutoff", "Partial notes", "length",
                        "mock", OpenRouterUsage(prompt_tokens=10, completion_tokens=100, cost=.01),
                        assistant_message={"role": "assistant", "reasoning": "Earlier claim withdrawn. Idempotence holds."})
                if request.kind is RequestKind.CHEATSHEET:
                    self.calls.append((model, request, reasoning))
                    return OpenRouterCompletion(request, model, model, "summary", self.notes, "stop",
                        "mock", OpenRouterUsage(prompt_tokens=10, completion_tokens=5, cost=.01))
                return super().complete(request, model=model, reasoning=reasoning, on_response=on_response)
        client = TruncatedClient((exam,), notes="Idempotence holds.\n" * 300, check_count=0)
        with TemporaryDirectory() as directory:
            report = run_experiment((exam,), explorers={"a": ModelPolicy()}, receivers={"r": ModelPolicy()},
                protocol=Protocol(guide_pairing="all", plots=False, repetitions=1), client=client, output=Path(directory)/"run",
                bank_id="b")
            run = json.loads((Path(directory)/"run/run.json").read_text())
        preparation = [request for _, request, _ in client.calls if request.kind is RequestKind.CHEATSHEET]
        self.assertEqual(len(preparation), 2)  # exploration + direct compression, no wrap-up
        self.assertIn("Earlier claim withdrawn", preparation[1].prompt)
        self.assertTrue(run['guides'][0]['source']['recovered_from_truncation'])
        delivered = run['guides'][0]
        self.assertLessEqual(count_tokens(delivered['notes']), 700)
        self.assertEqual(delivered['source']['cutoff']['original_notes'], client.notes)
        assisted = [request for _, request, _ in client.calls if request.kind is RequestKind.ASSISTED_ANSWER]
        self.assertTrue(all(delivered['notes'] in request.prompt and client.notes not in request.prompt
                            for request in assisted))
        self.assertEqual(report['compression_usage']['attempts'], 1)
        self.assertEqual(report['rows'][0]['guide_failures'], 0)

    def test_imported_guides_are_capped_before_recording_and_answering(self):
        exam = fixture()
        original = Guide("saved", exam.theory.id, 0, "Imported result.\n" * 400, kind="existing")
        client = FakeClient((exam,))
        with TemporaryDirectory() as directory:
            root = Path(directory)/"run"
            run_experiment((exam,), explorers={}, receivers={"r": ModelPolicy()}, guides=(original,),
                protocol=Protocol(guide_pairing="all", plots=False, repetitions=1,
                                  include_baseline=False, guide_max_tokens=650),
                client=client, output=root, bank_id="test")
            run = json.loads((root/"run.json").read_text())
        delivered = run['guides'][0]
        self.assertEqual(run['plan']['protocol']['guide_max_tokens'], 650)
        self.assertLessEqual(count_tokens(delivered['notes']), 650)
        self.assertEqual(delivered['source']['cutoff']['original_notes'], original.notes)
        self.assertEqual(delivered['source']['cutoff']['original_guide_id'], original.id)
        self.assertNotEqual(delivered['id'], original.id)
        self.assertTrue(all(p['guide_id'] == delivered['id'] for p in run['predictions']))
        self.assertTrue(all(delivered['notes'] in request.prompt and original.notes not in request.prompt
                            for _, request, _ in client.calls))

    def test_cheatsheet_mode_reaches_explorer_and_isolated_resume(self):
        exam = fixture()
        models = {"a": ModelPolicy()}
        protocol = Protocol(plots=False, repetitions=1, exploration_mode="cheatsheet")
        client = FakeClient((exam,))
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            run_experiment((exam,), explorers=models, receivers=models, protocol=protocol,
                           client=client, output=root, bank_id="bank")
            run = json.loads((root / "run.json").read_text())
            self.assertEqual(run["status"], "completed")
            self.assertEqual(run["plan"]["protocol"]["exploration_mode"], "cheatsheet")
            requests = [r for _, r, _ in client.calls if r.kind is RequestKind.CHEATSHEET]
            self.assertEqual(len(requests), 1)
            prompt = requests[0].prompt
            # Generic examples can overlap with the fixture's exam questions.
            expected = render_prompt("exploration/prompts/cheatsheet.md",
                                     checker_section="", theory=exam.theory.text)
            self.assertEqual(prompt, expected)
            for subject in ("Basic laws", "Derived structure", "Added assumptions",
                            "Axiom ablation", "Equational"):
                self.assertIn(subject, prompt)
            artifacts = [json.loads(p.read_text()) for p in (root / "artifacts").glob("*.json")]
            self.assertTrue(any(a["settings"].get("settings", {}).get("mode") == "cheatsheet"
                                for a in artifacts))
            calls_before = len(client.calls)
            with self.assertRaisesRegex(ValueError, "resume configuration"):
                run_experiment((exam,), explorers=models, receivers=models,
                               protocol=replace(protocol, exploration_mode="exploration"),
                               client=client, output=root, bank_id="bank", resume=True)
            self.assertEqual(len(client.calls), calls_before)

    def test_full_panel_reuses_baselines_scores_all_cells_and_records_cost(self):
        exams = (fixture(), fixture(True))
        models = {m: ModelPolicy(max_tokens=14000, reasoning="low", concurrency=2, family=m) for m in ("a", "b")}
        protocol = Protocol(guide_pairing="all", plots=False, repetitions=2)
        plan = experiment_plan(exams, models, models, protocol)
        self.assertEqual(plan["max_exploration_calls"], 8)
        self.assertEqual(plan["max_compression_calls"], 8)
        self.assertEqual(plan["baseline_calls"], 48)
        self.assertEqual(plan["assisted_calls"], 96)
        client = FakeClient(exams)
        with TemporaryDirectory() as directory, patch(
                "equational.exploration.session.CheckerSession", side_effect=AssertionError("no pipeline checker")):
            report = run_experiment(exams, explorers=models, receivers=models, protocol=protocol, client=client,
                                    output=Path(directory)/"run", bank_id="frozen-bank")
            self.assertEqual(len(client.calls), plan["max_total_calls_before_retries"]
                             - plan['max_compression_calls'])
            self.assertEqual(len(report["cells"]), 4)
            for _, request, _ in client.calls:
                self.assertEqual(request.tools, ())
                self.assertNotIn("check_entailment", request.prompt)
                self.assertNotIn("check_countermodel", request.prompt)
            self.assertTrue(all(c["baseline_accuracy"] == .5 and c["assisted_accuracy"] == 1 and c["gain"] == .5 for c in report["cells"]))
            self.assertEqual(sum(c["own_model"] for c in report["cells"]), 2)
            self.assertEqual(report["rows"][0]["gain_standard_error"], 0)
            self.assertEqual(report["usage"]["cost"]["missing"], 0)
            self.assertAlmostEqual(report["usage"]["cost"]["reported"], len(client.calls)*.01)
            self.assertEqual(report["usage_by_model"]["a"]["exploration"]["attempts"], 4)
            self.assertEqual(report["usage_by_model"]["a"]["compression"]["attempts"], 0)
            self.assertEqual(report["usage_by_model"]["a"]["baseline"]["attempts"], 24)
            self.assertEqual(report["usage_by_model"]["a"]["assisted"]["attempts"], 48)
            state = json.loads((Path(directory)/"run"/"run.json").read_text())
            self.assertFalse((Path(directory)/"run"/"guides").exists())
            by_id = {g["id"]: g for g in state["guides"]}
            self.assertEqual(len(by_id), len(state["guides"]))
            self.assertTrue(all(p["guide_id"] is None or p["guide_id"] in by_id for p in state["predictions"]))
            for model, request, _ in client.calls:
                self.assertNotIn("SECRET_TEMPLATE", request.prompt)
                if request.kind in (RequestKind.BASELINE_ANSWER, RequestKind.ASSISTED_ANSWER):
                    self.assertEqual(request.output_budget.limit, 14000)
                    self.assertEqual(request.prompt.count("\n\nQuestion:\n"), 1)
                    self.assertNotIn("Investigation round", request.prompt)
                if request.kind is RequestKind.BASELINE_ANSWER:
                    self.assertNotIn("A compact guide", request.prompt)
            self.assertTrue((Path(directory)/"run"/"report.md").is_file())

    def test_guided_only_run_makes_no_baseline_calls(self):
        exam = fixture()
        protocol = Protocol(guide_pairing="all", plots=False, repetitions=1, include_baseline=False)
        plan = experiment_plan(
            (exam,), {"a": ModelPolicy()}, {"r": ModelPolicy()}, protocol)
        self.assertEqual(plan["baseline_calls"], 0)
        self.assertEqual(plan["assisted_calls"], len(exam.questions))
        client = FakeClient((exam,))
        with TemporaryDirectory() as directory:
            root = Path(directory)/"run"
            report = run_experiment(
                (exam,), explorers={"a": ModelPolicy()},
                receivers={"r": ModelPolicy()}, protocol=protocol, client=client,
                output=root, bank_id="b")
            markdown = (root/"report.md").read_text()
        answer_kinds = [request.kind for _, request, _ in client.calls
                        if request.kind in (RequestKind.BASELINE_ANSWER,
                                            RequestKind.ASSISTED_ANSWER)]
        self.assertNotIn(RequestKind.BASELINE_ANSWER, answer_kinds)
        self.assertEqual(answer_kinds.count(RequestKind.ASSISTED_ANSWER),
                         len(exam.questions))
        self.assertEqual(report["baselines"], {})
        self.assertIsNone(report["cells"][0]["baseline_accuracy"])
        self.assertIsNone(report["cells"][0]["gain"])
        self.assertEqual(report["receiver_budget_audit"]["mode"],
                         "completion_only")
        self.assertIn("No no-guide baseline was requested", markdown)

    def test_failures_are_in_denominator_and_have_separate_status(self):
        exam = fixture()
        guide = Guide("saved", exam.theory.id, 0, "notes", kind="existing")
        with TemporaryDirectory() as directory:
            report = run_experiment((exam,), explorers={}, receivers={"r": ModelPolicy()}, guides=(guide,),
                                    protocol=Protocol(repetitions=1, guide_pairing="all", plots=False),
                                    client=FakeClient((exam,), malformed=True), output=Path(directory)/"run", bank_id="b")
        self.assertEqual(report["statuses"], {"invalid": 12})
        self.assertEqual(report["cells"][0]["assisted_accuracy"], 0)
        self.assertIsNone(report["cells"][0]["gain_standard_error"])

    def test_failed_guide_blocks_answers_and_retries_only_on_resume(self):
        exam = fixture()
        client = FakeClient((exam,), notes="")
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            options = dict(explorers={"a": ModelPolicy()}, receivers={"r": ModelPolicy()},
                protocol=Protocol(guide_pairing="all", plots=False, repetitions=1),
                client=client, output=root, bank_id="b")
            for resume in (False, True):
                with self.assertRaisesRegex(ValueError, "guide preparation failed"):
                    run_experiment((exam,), **options, resume=resume)
                run = json.loads((root / "run.json").read_text())
                self.assertEqual(run["status"], "blocked_on_guides")
                self.assertEqual(run["predictions"], [])
                self.assertFalse((root / "report.json").exists())
                self.assertTrue(all(request.kind is RequestKind.CHEATSHEET for _, request, _ in client.calls))
            self.assertEqual(len(client.calls), 2)
            client.notes = "Usable exploration notes."
            report = run_experiment((exam,), **options, resume=True)
            self.assertEqual(len(list((root / "preparation-failures").glob("*.json"))), 2)
        self.assertEqual(len(client.calls), 15)  # Three preparations, twelve answers.
        self.assertEqual(report["usage"]["attempts"], 15)
        self.assertAlmostEqual(report["usage"]["cost"]["reported"], .15)
        self.assertEqual(report["rows"][0]["guide_failures"], 0)
        self.assertEqual(report["rows"][0]["assisted_accuracy"], 1)
        self.assertNotIn("skipped", report["statuses"])

    def test_standard_answer_failure_is_unresolved_and_completed_answers_are_reused(self):
        exam = fixture()

        class FailedBaseline(FakeClient):
            def complete(self, request, **kwargs):
                result = super().complete(request, **kwargs)
                if (request.kind is RequestKind.BASELINE_ANSWER
                        and request.prompt.endswith("\n\nQuestion:\n" + exam.questions[0].candidate.text)):
                    raise OpenRouterError("request rejected", status_code=400)
                return result

        client = FailedBaseline((exam,), check_count=0)
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            options = dict(explorers={"model": ModelPolicy()}, receivers={"model": ModelPolicy()},
                           protocol=Protocol(plots=False, repetitions=1), client=client,
                           output=root, bank_id="bank")
            for resume in (False, True):
                with self.assertRaisesRegex(ValueError, "1 answer requests remain unresolved"):
                    run_experiment((exam,), **options, resume=resume)
                saved = json.loads((root / "run.json").read_text())
                self.assertEqual(saved["status"], "unresolved")
                self.assertEqual(len(saved["predictions"]), 12)
                self.assertEqual(sum(p["status"] == "valid" for p in saved["predictions"]), 11)
                missing = next(p for p in saved["predictions"] if p["status"] == "unresolved")
                self.assertIsNone(missing["correct"])
                self.assertIn("request rejected", missing["error"])
                self.assertEqual(len(client.calls), 13)
                self.assertFalse((root / "report.json").exists())
                self.assertFalse((root / "report.md").exists())

    def test_mixed_preparation_outcomes_resume_without_losing_repetitions(self):
        class FailedThirdExploration(FakeClient):
            def complete(self, request, **kwargs):
                notes = self.notes
                if len(self.calls) == 2:
                    self.notes = ""
                try:
                    return super().complete(request, **kwargs)
                finally:
                    self.notes = notes

        for exams in ((fixture(),), (fixture(), fixture(True))):
            with self.subTest(theories=len(exams)), TemporaryDirectory() as directory:
                root = Path(directory) / "run"
                client = FailedThirdExploration(exams)
                options = dict(explorers={"model": ModelPolicy(concurrency=1)},
                    receivers={"model": ModelPolicy()}, protocol=Protocol(plots=False, repetitions=3),
                    client=client, output=root, bank_id="bank")
                with self.assertRaisesRegex(ValueError, "guide preparation failed"):
                    run_experiment(exams, **options)
                blocked = json.loads((root / "run.json").read_text())
                self.assertEqual(blocked["predictions"], [])
                self.assertFalse((root / "report.json").exists())
                self.assertEqual({g["condition"] for g in blocked["guides"]}, {"guide-500"})
                good_ids = {g["id"] for g in blocked["guides"] if g["status"] == "succeeded"}
                report = run_experiment(exams, **options, resume=True)
                run = json.loads((root / "run.json").read_text())
                self.assertTrue(good_ids <= {g["id"] for g in run["guides"]})
                self.assertEqual(len(run["guides"]), 3 * len(exams))
                self.assertEqual(run["status"], "completed")
                self.assertEqual(len(report["rows"]), 1)
                self.assertEqual(report["rows"][0]["assisted_accuracy"], 1)
                self.assertEqual(report["rows"][0]["guide_failures"], 0)
                self.assertNotIn("skipped", report["statuses"])
                for theory in report["cells"][0]["theories"]:
                    self.assertEqual(theory["assisted_profile"]["answers"], 18)
                preparation = [r for _, r, _ in client.calls if r.kind is RequestKind.CHEATSHEET]
                self.assertEqual(len(preparation), 3 * len(exams) + 1)


if __name__ == "__main__":
    unittest.main()
