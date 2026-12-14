from copy import deepcopy
import csv
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from equational.experiments_diversity import CheckerProtocol, analyze_explorations, run_checker_experiment, tag_queries
from equational.experiments_diversity.analysis import load_runs, request_keys, summarize
from equational.experiments_diversity.pooled import accumulation_curve, summarize_usage
from equational.experiments_diversity.topics import parse_topics
from equational.exploration.session import explore
from equational.exploration.settings import ExplorationSettings
from equational.inference.openrouter import OpenRouterCompletion, OpenRouterError, OpenRouterUsage
from equational.inference.policy import ModelPolicy
from equational.persistence import write_json
from equational.syntax.identities import parse_identity
from equational.theories.records import Theory


THEORY = Theory("idempotence", (parse_identity("x*x=x"),))


def check(conclusion="x*y=y*x", *, tool="check_entailment", status="unresolved", assumptions=None, table=None):
    arguments = {"conclusion": conclusion, "assumptions": assumptions or []}
    if table is not None:
        arguments["table"] = table
    public = {"refuted": "refuted_countermodel" if tool == "check_countermodel" else "refuted_entail",
              "invalid_request": "unresolved", "quota_exhausted": "unresolved"}.get(status, status)
    return {"tool_call": {"function": {"name": tool, "arguments": json.dumps(arguments)}},
            "response": public, "result": {"status": status, "backend": "test", "detail": "PRIVATE_DIAGNOSTIC"},
            "elapsed_seconds": 0.01}


def run(run_id, checks=(), *, model="model/a", condition_id="condition", status="succeeded"):
    return {"run_id": run_id, "model": model, "theory_id": THEORY.id, "theory": THEORY.text,
            "condition_id": condition_id, "condition": {"checker_quota": 100},
            "checks_used": len(checks), "checks": list(checks), "status": status, "repetition": 0}


class Explorer:
    """Exercise the real shared session and reflexivity checker, with fake inference."""
    def __init__(self, stop_after=None, truncate=False):
        self.stop_after, self.truncate, self.calls = stop_after, truncate, []

    def complete(self, request, *, model, reasoning=None, on_response=None):
        self.calls.append(request)
        checks = sum(m["role"] == "tool" for m in request.messages)
        if request.tools and request.tool_choice != "none" and (self.stop_after is None or checks < self.stop_after):
            message = {"role": "assistant", "content": "", "tool_calls": [{"id": f"call-{checks}",
                       "type": "function", "function": {"name": "check_entailment", "arguments": '{"conclusion":"x=x"}'}}]}
            finish = "tool_calls"
        else:
            message = {"role": "assistant", "content": "PRIVATE_FINAL_ACCOUNT"}
            finish = "length" if self.truncate else "stop"
        if on_response:
            on_response({"choices": [{"message": message, "finish_reason": finish}]})
        return OpenRouterCompletion(request, model, model, "fake", message["content"], finish, "offline",
                                    OpenRouterUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
                                    assistant_message=message)


class Judge:
    def __init__(self, malformed=False):
        self.calls, self.malformed = [], malformed

    def complete(self, request, *, model, reasoning=None, on_response=None):
        self.calls.append(request)
        rows = json.loads(request.prompt.split("Requests:\n\n", 1)[1])
        content = "bad json" if self.malformed else json.dumps({"topics": [{"id": "T01", "name": "Commutativity",
            "description": "Tests commutativity.", "query_ids": [r["id"] for r in rows]}], "unclassified_query_ids": []})
        if on_response:
            on_response({"content": content})
        return OpenRouterCompletion(request, model, model, "fake-judge", content, "stop", "offline",
                                    OpenRouterUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2))


class AnalysisTests(unittest.TestCase):
    def test_accumulation_matches_exhaustive_pools_including_empty_runs(self):
        for sets in ([set(), set()], [{"a"}, {"a"}, {"a"}], [{"a"}, {"b"}, {"c"}],
                     [{"a", "b"}, {"b", "c"}, set(), {"c"}]):
            curve = accumulation_curve(sets)
            previous = 0
            for row in curve:
                pools = list(combinations(sets, row["pool_size"]))
                expected = sum(len(set().union(*pool)) for pool in pools) / len(pools)
                self.assertAlmostEqual(row["expected_distinct"], expected)
                self.assertAlmostEqual(row["expected_added"], expected - previous)
                previous = expected

    def test_statement_frequencies_merge_tools_and_include_failed_zero_check_runs(self):
        checks = [check(), check("a*b=b*a"),
                  check(tool="check_countermodel", table=[[0, 0], [1, 1]], status="refuted")]
        report = summarize([run("E01", checks), run("E02", [check()]), run("E03", status="failed"),
                            run("E04", [check()], model="model/b"), run("E05", [check()], condition_id="other")])
        row = next(r for r in report["statement_counts"] if r["group_id"] == "G01")
        self.assertEqual((row["run_count"], row["runs_total"], row["occurrences"], row["resolved_run_count"]), (2, 3, 4, 1))
        self.assertEqual(len(row["request_keys"]), 2)
        self.assertEqual(len(report["group_summary"]), 3)
        group = report["group_summary"][0]
        self.assertEqual((group["pooled_statements"], group["pooled_resolved_statements"], group["succeeded_runs"]), (1, 1, 2))
        self.assertAlmostEqual(group["mean_statements_per_run"], 2 / 3)
        self.assertAlmostEqual(group["last_run_added_resolved_statements"], 1 / 3)
        self.assertAlmostEqual(group["mean_statements_jaccard"], 1 / 3)

    def test_usage_preserves_missing_entries_and_does_not_add_reasoning_twice(self):
        usage = summarize_usage([{"completion_tokens": 10, "reasoning_tokens": 7, "cost": .1}, None])
        self.assertEqual(usage["completion_tokens"], {"reported": 10, "missing": 1})
        self.assertEqual(usage["cost"], {"reported": .1, "missing": 1})
        self.assertEqual(usage["prompt_tokens"], {"reported": 0, "missing": 2})

    def test_request_identity_and_statement_identity(self):
        def keys(tool="check_entailment", **request):
            return request_keys("theory", tool, json.dumps(request))[:2]
        first = keys(conclusion="(x*y)*z=x*(y*z)", assumptions=["x*x=x", "x*y=y*x"])
        same = keys(conclusion="a*(b*c)=(a*b)*c", assumptions=["q*p=p*q", "a=a*a", "r*r=r"])
        self.assertEqual(first, same)
        self.assertNotEqual(first[0], keys(conclusion="(x*y)*z=x*(y*z)", assumptions=["x*x=x"])[0])
        left = keys("check_countermodel", conclusion="x*y=y*x", table=[[0, 0], [1, 1]])
        right = keys("check_countermodel", conclusion="b*a=a*b", table=[[0, 1], [0, 1]])
        entail = keys(conclusion="x*y=y*x")
        self.assertNotEqual(left[0], right[0])
        self.assertNotEqual(left[0], entail[0])
        self.assertEqual(left[1], right[1])
        self.assertEqual(left[1], entail[1])

    def test_repetition_resolutions_and_failures_are_distinct(self):
        checks = [check(), check("b*a=a*b", status="refuted"),
                  check(tool="check_countermodel", table=[[0, 0], [1, 1]], status="refuted"),
                  check("x*x=x", tool="check_countermodel", table=[[0]], status="invalid_countermodel"),
                  check(status="invalid_request"), check(status="quota_exhausted")]
        checks[4]["tool_call"]["function"]["arguments"] = "{broken"
        report = summarize([run("E01", checks, status="failed"), run("E02", [check()], model="model/b"),
                            run("E03", [check()], condition_id="other"), run("E04")])
        row = report["run_summary"][0]
        self.assertEqual((row["submissions"], row["valid_requests"], row["unique_requests"], row["repeated_requests"]), (6, 4, 3, 1))
        self.assertEqual((row["unique_statements"], row["resolved_statements"], row["invalid_countermodels"]), (2, 1, 1))
        sequence = report["queries"][:6]
        self.assertEqual([q["cumulative_unique_requests"] for q in sequence], [1, 1, 2, 3, 3, 3])
        self.assertEqual([q["cumulative_resolved_statements"] for q in sequence], [0, 1, 1, 1, 1, 1])
        self.assertEqual(sequence[1]["first_occurrence"], "E01-Q001")
        self.assertTrue(sequence[1]["newly_resolved"])
        self.assertFalse(sequence[2]["newly_resolved"])
        self.assertEqual(len(report["overlap"]), 3)
        comparison = report["overlap"][0]
        self.assertEqual(comparison["shared_requests"], 1)
        self.assertEqual(comparison["requests_jaccard"], 1 / 3)
        shared = next(q for q in report["query_counts"] if q["condition_id"] == "condition" and q["run_count"] == 2)
        self.assertEqual(shared["occurrences"], 3)
        empty = summarize([run("E01"), run("E02")])["overlap"][0]
        self.assertIsNone(empty["requests_jaccard"])

    def test_solver_outputs_do_not_define_request_identity(self):
        a, b = check("x*x=x", status="refuted"), check("x*y=y*x", status="refuted")
        a["result"]["countermodel"] = b["result"]["countermodel"] = [[0, 0], [1, 1]]
        report = summarize([run("E01", [a, b])])
        self.assertEqual(report["run_summary"][0]["unique_requests"], 2)


class RunnerTests(unittest.TestCase):
    def test_flex_capacity_error_is_retried_on_flex_without_repeating_generated_output(self):
        class FlakyExplorer(Explorer):
            def __init__(self):
                super().__init__()
                self.tiers = []

            def complete(self, request, *, model, service_tier=None, **kwargs):
                self.tiers.append(service_tier)
                if len(self.tiers) == 2:
                    kwargs["on_response"]({"error": {"code": 502, "message": "Flex temporarily unavailable"}})
                    raise OpenRouterError("Flex temporarily unavailable", status_code=502)
                return super().complete(request, model=model, **kwargs)

        with TemporaryDirectory() as directory, patch("equational.inference.execution.sleep"):
            root = Path(directory) / "experiment"
            client = FlakyExplorer()
            report = run_checker_experiment([THEORY], explorers={"model/a": ModelPolicy(max_tokens=1000)},
                protocol=CheckerProtocol(repetitions=1, checker_quota=2), output=root, client=client,
                service_tiers={"model/a": "flex"})
            self.assertEqual(client.tiers, ["flex"] * 4)
            self.assertEqual([len(request.messages) for request in client.calls], [1, 3, 5])
            self.assertEqual(report["run_summary"][0]["checks_used"], 2)
            self.assertEqual(report["run_summary"][0]["completion_tokens_reported"], 3)
            self.assertEqual(report["run_summary"][0]["completion_tokens_missing"], 1)
            self.assertEqual(report["runs"][0]["status"], "succeeded")
            audit = json.loads(next(root.glob("responses/**/audit/exploration-002.json")).read_text())
            self.assertEqual([a["status_code"] for a in audit["attempts"]], [502, None])

    def test_service_tier_reaches_every_turn_only_for_selected_model(self):
        class TierExplorer(Explorer):
            def __init__(self):
                super().__init__()
                self.tiers = []

            def complete(self, request, *, model, service_tier=None, **kwargs):
                self.tiers.append((model, service_tier))
                return super().complete(request, model=model, **kwargs)

        with TemporaryDirectory() as directory:
            root = Path(directory) / "experiment"
            client = TierExplorer()
            policy = ModelPolicy(max_tokens=1000)
            report = run_checker_experiment([THEORY], explorers={"model/a": policy, "model/b": policy},
                protocol=CheckerProtocol(repetitions=1, checker_quota=2), output=root, client=client,
                service_tiers={"model/a": "flex"})
            self.assertEqual(client.tiers, [("model/a", "flex")] * 3 + [("model/b", None)] * 3)
            self.assertEqual([r["requested_service_tier"] for r in report["runs"]], ["flex", None])
            self.assertEqual(json.loads((root / "plan.json").read_text())["service_tiers"], {"model/a": "flex"})
            self.assertEqual(analyze_explorations([root], output=Path(directory) / "again"), report)

    def test_parallel_runs_overlap_and_keep_independent_sessions_and_planned_order(self):
        barrier = Barrier(3)

        class ConcurrentExplorer(Explorer):
            def complete(self, request, **kwargs):
                if len(request.messages) == 1:
                    barrier.wait(timeout=10)
                return super().complete(request, **kwargs)

        with TemporaryDirectory() as directory:
            root = Path(directory) / "experiment"
            report = run_checker_experiment([THEORY], explorers={"model/a": ModelPolicy(max_tokens=1000)},
                protocol=CheckerProtocol(repetitions=3, checker_quota=2, concurrency=3),
                output=root, client=ConcurrentExplorer())
            self.assertEqual([r["repetition"] for r in report["runs"]], [0, 1, 2])
            self.assertEqual(len({r["transcript_path"] for r in report["runs"]}), 3)
            self.assertTrue(all(r["checks_used"] == 2 for r in report["run_summary"]))
            self.assertEqual(report["group_summary"][0]["completion_tokens_reported"], 9)
            self.assertEqual(report["group_summary"][0]["cost_missing"], 9)
            self.assertNotIn("PRIVATE_FINAL_ACCOUNT", json.dumps(report))
            for name in ("statement_counts.csv", "pooled_curve.csv", "group_summary.csv", "checker_summary_G01.png", "checker_summary_G01.pdf"):
                self.assertGreater((root / "analysis" / name).stat().st_size, 0)
            again = analyze_explorations([root], output=Path(directory) / "again")
            self.assertEqual(again, report)

    def test_independent_models_and_repetitions_keep_labels_on_reanalysis(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "experiment"
            client = Explorer()
            policy = ModelPolicy(max_tokens=1000)
            report = run_checker_experiment([THEORY], explorers={"model/a": policy, "model/b": policy},
                protocol=CheckerProtocol(repetitions=2, checker_quota=2), output=root, client=client)
            self.assertEqual(len(report["runs"]), 4)
            self.assertEqual(len(report["overlap"]), 6)
            self.assertEqual(len(client.calls), 12)
            self.assertTrue(all(row["checks_used"] == 2 for row in report["run_summary"]))
            self.assertEqual(len({r["transcript_path"] for r in report["runs"]}), 4)
            again = analyze_explorations([root], output=Path(directory) / "again")
            self.assertEqual(again, report)

    def test_large_quota_runs_without_judge_and_reports_all_requests(self):
        client = Explorer()
        with TemporaryDirectory() as directory:
            root = Path(directory) / "experiment"
            report = run_checker_experiment([THEORY], explorers={"model/a": ModelPolicy(max_tokens=1000)},
                protocol=CheckerProtocol(repetitions=1), output=root, client=client)
            row = report["run_summary"][0]
            self.assertEqual((row["checks_used"], row["unique_requests"], row["repeated_requests"]), (100, 1, 99))
            self.assertEqual(row["resolved_statements"], 1)
            self.assertEqual(len(client.calls), 101)
            self.assertEqual(json.loads((root / "run.json").read_text())["status"], "completed")
            self.assertFalse((root / "exams").exists())
            loaded = load_runs([root, next((root / "artifacts").glob("*.json"))])
            self.assertEqual(len(loaded), 1)
            reanalyzed = analyze_explorations([root], output=Path(directory) / "again")
            self.assertEqual(reanalyzed["query_counts"], report["query_counts"])
            with (root / "analysis" / "query_sequence.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 100)

    def test_partial_and_zero_check_runs_survive_collection(self):
        with TemporaryDirectory() as directory:
            for name, client, used in (("partial", Explorer(stop_after=1, truncate=True), 1),
                                       ("zero", Explorer(stop_after=0), 0)):
                root = Path(directory) / name
                report = run_checker_experiment([THEORY], explorers={"model/a": ModelPolicy()},
                    protocol=CheckerProtocol(repetitions=1, checker_quota=2), output=root, client=client)
                self.assertEqual(report["run_summary"][0]["checks_used"], used)
                expected = "completed_with_failures" if name == "partial" else "completed"
                self.assertEqual(json.loads((root / "run.json").read_text())["status"], expected)

    def test_old_checker_free_data_is_rejected(self):
        with TemporaryDirectory() as directory:
            explore(THEORY, "model/a", ModelPolicy(), ExplorationSettings(checker_quota=0),
                    Explorer(stop_after=0), root=directory)
            with self.assertRaisesRegex(ValueError, "checker-free"):
                analyze_explorations([directory], output=Path(directory) / "analysis")
            self.assertFalse((Path(directory) / "analysis").exists())


class TopicTests(unittest.TestCase):
    def test_membership_validation(self):
        good = {"topics": [{"id": "T01", "name": "Topic", "description": "Description", "query_ids": ["Q001"]}],
                "unclassified_query_ids": ["Q002"]}
        self.assertEqual(parse_topics(json.dumps(good), ["Q001", "Q002"]), good)
        for ids in (["missing"], ["Q001", "Q001"], ["Q001", "Q002"], []):
            bad = deepcopy(good)
            bad["topics"][0]["query_ids"] = ids
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                parse_topics(json.dumps(bad), ["Q001", "Q002"])

    def test_judge_only_sees_unique_requests_and_counts_each_run_once(self):
        report = summarize([run("E01", [check(), check("a*b=b*a", status="refuted")]),
                            run("E02", [check(status="proved")], model="model/b"), run("E03")])
        report["runs"][0]["notes"] = "PRIVATE_FINAL_ACCOUNT"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            write_json(path, report)
            original = path.read_bytes()
            client = Judge()
            output = Path(directory) / "topics"
            with patch("equational.experiments_diversity.topics.count_tokens", return_value=100):
                topics = tag_queries(path, judge=("judge", ModelPolicy(max_tokens=2000)), output=output,
                                    context_tokens=10000, client=client)
            self.assertEqual(len(client.calls), 1)
            prompt = client.calls[0].prompt
            for excluded in ("PRIVATE_DIAGNOSTIC", "PRIVATE_FINAL_ACCOUNT", "model/a", "model/b", "refuted_entail"):
                self.assertNotIn(excluded, prompt)
            self.assertEqual(len(json.loads(prompt.split("Requests:\n\n", 1)[1])), 1)
            self.assertEqual(topics["topics"][0]["query_ids"], ["E01-Q001", "E01-Q002", "E02-Q001"])
            with (output / "topic_counts.csv").open() as stream:
                counts = list(csv.DictReader(stream))
            overall = next(row for row in counts if not row["model"])
            self.assertEqual((overall["runs_covered"], overall["runs_total"]), ("2", "3"))
            self.assertEqual(path.read_bytes(), original)

    def test_context_preflight_and_malformed_judge_leave_objective_report_intact(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            write_json(path, summarize([run("E01", [check()])]))
            original = path.read_bytes()
            client = Judge(malformed=True)
            output = Path(directory) / "too-small"
            with patch("equational.experiments_diversity.topics.count_tokens", return_value=100):
                with self.assertRaisesRegex(ValueError, "larger context"):
                    tag_queries(path, judge=("judge", ModelPolicy()), output=output, context_tokens=1, client=client)
                self.assertFalse(output.exists())
                self.assertEqual(client.calls, [])
                output = Path(directory) / "bad-response"
                with self.assertRaises(ValueError):
                    tag_queries(path, judge=("judge", ModelPolicy()), output=output, context_tokens=20000, client=client)
            self.assertEqual(json.loads((output / "run.json").read_text())["status"], "failed")
            self.assertTrue(list((output / "responses").rglob("*.raw.json")))
            self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
