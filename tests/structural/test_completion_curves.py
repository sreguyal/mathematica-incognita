import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
import unittest

from equational.evaluation.completion_curves import Answer, ExamRun, completion_curve, estimate, load_runs, within_theory_spread
from equational.evaluation.statistics import mean_and_standard_error
from equational.experiments_utility.config import Protocol
from equational.experiments_utility.design import experiment_plan
from equational.experiments_utility.structural import run_experiment
from equational.inference.policy import ModelPolicy
from equational.inference.records import RequestKind
from tests.structural.test_structural import fixture, FakeClient


def native_fixture():
    guides, rows = [], []
    for repetition in range(2):
        guide_id = f"guide-{repetition}"
        guides.append(dict(id=guide_id, author="model", theory_id="theory", repetition=repetition))
        for condition in ("baseline", "guided"):
            for question in ("a", "b"):
                rows.append(dict(receiver="model", theory_id="theory", condition=condition,
                    question_id=question, truth="follows", guide_id=guide_id if condition == "guided" else None,
                    repetition=repetition, budget=dict(completion_limit=10000),
                    original=dict(correct=question == "a", status="valid"),
                    correct=True, final_answer=dict(queried=True),
                    usage=dict(completion_tokens=100, reasoning_tokens=75)))
    return dict(format_version=2, run_id="launch-1", status="completed",
                theories=[dict(id="theory", name="Theory", questions=[dict(id=q, truth="follows") for q in ("a", "b")])],
                plan=dict(baseline_calls=4, assisted_calls=4,
                          protocol=dict(include_baseline=True, repetitions=2),
                          receivers=dict(model=dict(max_tokens=10000, reasoning="medium"))),
                guides=guides, predictions=rows)


class CompletionCurveTests(unittest.TestCase):
    def test_explicit_transfer_author_keeps_cross_model_guides(self):
        data = native_fixture()
        data['plan']['protocol']['guide_pairing'] = 'all'
        for guide in data['guides']:
            guide['author'] = 'gpt-author'
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'run.json'
            path.write_text(json.dumps(data))
            self.assertEqual(len(load_runs([path])), 2)
            runs = load_runs([path], guide_author='gpt-author')
            self.assertEqual(len(runs), 4)
            self.assertEqual(sum(r.condition == 'guided' for r in runs), 2)
            # The same source guide can legitimately be sent to two receivers.
            data['plan']['receivers']['second'] = data['plan']['receivers']['model'].copy()
            data['predictions'] += [dict(row, receiver='second') for row in data['predictions']]
            data['plan']['baseline_calls'] *= 2
            data['plan']['assisted_calls'] *= 2
            path.write_text(json.dumps(data))
            self.assertEqual(len(load_runs([path], guide_author='gpt-author')), 8)
            # Missing an entire transfer repeat must fail even when totals agree.
            data['predictions'] = [r for r in data['predictions']
                                   if not (r['condition'] == 'guided' and r['repetition'] == 1)]
            data['plan']['assisted_calls'] -= 4
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'missing planned guided repetition'):
                load_runs([path], guide_author='gpt-author')

    def test_equal_theory_statistics_with_unequal_repetitions(self):
        average, error = mean_and_standard_error([[20, 30], [70, 80, 90]])
        self.assertEqual(average, (25+80)/2)
        self.assertAlmostEqual(error**2, (50/2+100/3)/4)
        # Shifting a theory's difficulty must not change repetition uncertainty.
        shifted, shifted_error = mean_and_standard_error([[20, 30], [20, 30, 40]])
        self.assertEqual(shifted, (25+30)/2)
        self.assertEqual(shifted_error, error)

    def test_raw_denominator_tokens_and_equal_theory_standard_error(self):
        def run(theory, repetition, answers):
            return ExamRun("launch", "model", theory, theory, "baseline", repetition, None, 10000, tuple(answers))
        correct = Answer("a", True, "valid", 100)
        truncated = Answer("b", False, "truncated", 10000)
        invalid = Answer("c", False, "invalid", 200)
        runs = [run("small", 0, [correct]), run("small", 1, [correct]),
                run("large", 0, [correct, truncated, invalid]),
                run("large", 1, [correct, correct, invalid])]
        self.assertEqual(completion_curve(runs[2], [99, 100, 10000]), [0, 1/3, 1/3])
        spread = within_theory_spread(runs, [99, 100, 10000])
        self.assertEqual(spread[0], 0)
        self.assertAlmostEqual(spread[-1], 1/6)
        # Duplicating the collection of theories cannot shrink typical run spread.
        from dataclasses import replace
        duplicated = runs + [replace(r, theory_id=r.theory_id+"-copy") for r in runs]
        self.assertEqual(within_theory_spread(duplicated, [10000]), [spread[-1]])
        self.assertEqual(within_theory_spread(runs[:-1], [10000]), [None])
        ys, errors = estimate(runs, [99, 100, 10000])
        # Small theory mean=1, large theory mean=1/2, despite unequal exam sizes.
        self.assertEqual(ys, [0, .75, .75])
        self.assertAlmostEqual(errors[-1], 1/12)
        self.assertEqual(errors[0], 0)
        _, singleton = estimate(runs[:-1], [10000])
        self.assertEqual(singleton, [None])

    def test_loader_uses_original_scores_and_completion_tokens_once(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"run.json"
            path.write_text(json.dumps(native_fixture()))
            runs = load_runs([path])
            self.assertEqual(len(runs), 4)
            self.assertEqual(completion_curve(runs[0], [99, 100, 175]), [0, .5, .5])
            with self.assertRaisesRegex(ValueError, "duplicate experiment"):
                load_runs([path, path])

    def test_loader_rejects_incomplete_or_incompatible_data(self):
        def missing_question(data):
            data["predictions"][0]["question_id"] = "b"
        def missing_usage(data):
            data["predictions"][0]["usage"] = None
        def changed_cap(data):
            data["predictions"][0]["budget"]["completion_limit"] = 9999
        def charged(data):
            data["predictions"][0]["budget"]["charge_guide_input"] = True
        def historically_prompted(data):
            data["predictions"][0]["budget"]["budget_cue"] = True
        def failed(data):
            data["predictions"][0]["original"]["status"] = "failed"
        for mutate, message in ((missing_question, "duplicate questions"), (missing_usage, "token usage"),
                                (changed_cap, "cap differs"), (charged, "free guide"),
                                (historically_prompted, "no budget cue"), (failed, "failed request")):
            with self.subTest(message=message), TemporaryDirectory() as directory:
                data = native_fixture()
                mutate(data)
                path = Path(directory)/"run.json"
                path.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, message):
                    load_runs([path])

    def test_new_launch_ids_do_not_make_reused_guides_independent(self):
        with TemporaryDirectory() as directory:
            first, second = Path(directory)/"first.json", Path(directory)/"second.json"
            data = native_fixture()
            first.write_text(json.dumps(data))
            data["run_id"] = "another-launch"
            second.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "reused guide"):
                load_runs([first, second])

    def test_loader_does_not_pool_different_guide_cutoffs(self):
        for previous_cap in (None, 650):
            with self.subTest(previous_cap=previous_cap), TemporaryDirectory() as directory:
                paths = [Path(directory)/"first.json", Path(directory)/"second.json"]
                for index, cap in enumerate((previous_cap, 700)):
                    data = native_fixture()
                    data['run_id'] = f"launch-{index}"
                    if cap is not None:
                        data['plan']['protocol']['guide_max_tokens'] = cap
                    for guide in data['guides']:
                        guide['id'] += f"-{index}"
                    for row in data['predictions']:
                        if row['guide_id'] is not None:
                            row['guide_id'] += f"-{index}"
                    paths[index].write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "same guide maximum"):
                    load_runs(paths)


class RepeatedPipelineTests(unittest.TestCase):
    def test_default_pipeline_runs_independent_baselines_and_guides_and_plots(self):
        exams = (fixture(), fixture(True))
        models = {m: ModelPolicy(concurrency=2) for m in ("model-a", "model-b")}
        client = FakeClient(exams)
        plan = experiment_plan(exams, models, models, Protocol())
        self.assertEqual((plan["exploration_guides"], plan["baseline_calls"], plan["assisted_calls"]), (12, 72, 72))
        with TemporaryDirectory() as directory:
            root = Path(directory)/"run"
            report = run_experiment(exams, explorers=models, receivers=models, client=client, output=root, bank_id="test")
            data = json.loads((root/"run.json").read_text())
            runs = load_runs([root/"run.json"])
            self.assertEqual(data["status"], "completed")
            self.assertEqual(data["format_version"], 2)
            self.assertEqual(len(runs), 24)
            self.assertEqual(len(data["guides"]), 12)
            self.assertEqual(len(list((root/"exams/audit/predictions").glob("*.json"))), 144)
            self.assertEqual(len(list(root.glob("exams/audit/*/*/baseline-???.json"))), 72)
            self.assertEqual(len(report["cells"]), 2)
            self.assertTrue(all(cell["own_model"] for cell in report["cells"]))
            self.assertTrue(all(cell["baseline_standard_error"] == 0 for cell in report["cells"]))
            for filename in report["plots"].values():
                self.assertTrue(Path(filename).is_file(), filename)
            for model in models:
                for exam in exams:
                    for condition in ("baseline", "guided"):
                        selected = [r for r in runs if r.model == model and r.theory_id == exam.theory.id and r.condition == condition]
                        self.assertEqual([r.repetition for r in selected], [0, 1, 2])
            self.assertEqual(report["receiver_budget_audit"]["mode"], "completion_only")
        answers = [request for _, request, _ in client.calls if request.kind in
                   (RequestKind.BASELINE_ANSWER, RequestKind.ASSISTED_ANSWER)]
        self.assertEqual(len(answers), 144)
        self.assertTrue(all(r.output_budget.limit == 10000 for r in answers))
        self.assertTrue(all("remaining output budget" not in r.prompt for r in answers))

    def test_models_run_in_parallel_and_share_one_concurrency_limit_per_model(self):
        # Both models must enter their first call together. Each has one worker,
        # shared by exploration, compression and question answering.
        barrier, lock = Barrier(2, timeout=10), Lock()
        entered, active = set(), {}
        exam = fixture()
        class Client(FakeClient):
            def complete(self, request, *, model, **kwargs):
                with lock:
                    active[model] = active.get(model, 0) + 1
                    if active[model] > 1:
                        raise AssertionError("per-model concurrency exceeded")
                    first = model not in entered
                    entered.add(model)
                try:
                    if first:
                        barrier.wait()
                    return super().complete(request, model=model, **kwargs)
                finally:
                    with lock:
                        active[model] -= 1
        models = {m: ModelPolicy(concurrency=1) for m in ("a", "b")}
        with TemporaryDirectory() as directory:
            report = run_experiment((exam,), explorers=models, receivers=models,
                protocol=Protocol(repetitions=1, plots=False), client=Client((exam,)),
                output=Path(directory)/"run", bank_id="test")
        self.assertEqual(entered, {"a", "b"})
        self.assertEqual(report["statuses"], {"valid": 24})


class GainSummaryTests(unittest.TestCase):
    def test_summary_counts_ties_and_reports_only_actual_losses(self):
        import numpy as np
        from equational.evaluation.completion_heatmaps import HeatmapData, gain_summary_rows
        data = HeatmapData(("model",), ("a", "b", "c", "d"),
                           ("A", "B", "C", "D"), 400, np.array([0, 400, 800]),
                           np.array([400, 800]), np.full((1, 4, 2), 50.),
                           np.array([[[60., 40.], [50., 45.], [70., 50.], [40., 70.]]]), {})
        first, last = gain_summary_rows(data)
        self.assertEqual(first["median_gain_pp"], 5.)
        self.assertEqual(first["fraction_improved"], .5)
        self.assertEqual(last["median_gain_pp"], -2.5)
        self.assertEqual(last["fraction_improved"], .25)
        self.assertEqual(last["largest_losses"], "A: -10.000 pp; B: -5.000 pp")
