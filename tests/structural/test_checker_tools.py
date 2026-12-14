"""Quota enforcement, exact mathematical queries, and the native chat loop."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from equational.inference.openrouter import OpenRouterClient
from equational.certification.certifier import CertificationSettings
from equational.certification.certifier import Certifier
from equational.exploration.checker import CheckerSession
from equational.inference.policy import ModelPolicy
from equational.exploration.settings import ExplorationSettings
from equational.exploration.session import explore
from equational.theories.records import Theory
from equational.syntax.identities import parse_identity
from equational.certification.evidence import EntailmentCheck
from equational.syntax.tptp import axioms_to_tptp_problem, formula_to_tptp


THEORY = Theory("idempotent", (parse_identity("x*x=x"),))
SETTINGS = CertificationSettings(max_carrier_size=3, proof_seconds=.1, solver_timeout_ms=200)


def tool_response(name, arguments, call_id="call-1", finish="tool_calls"):
    return {"id": "generation-"+call_id, "choices": [{"finish_reason": finish, "message": {
        "role": "assistant", "content": None,
        "reasoning_details": [{"type": "reasoning.encrypted", "data": "opaque-"+call_id}],
        "tool_calls": [{"id": call_id, "type": "function", "function": {
            "name": name, "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments)}}],
    }}], "usage": {"cost": .01, "completion_tokens": 7}}


def final_response():
    return {"id": "final", "choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": 'A free-form guide with "quotes".\nSquares simplify; other claims require evidence.'}}],
        "usage": {"cost": .01, "completion_tokens": 10}}


class CheckerToolTests(unittest.TestCase):
    def test_entailment_queries_keep_additional_assumptions_scoped(self):
        session = CheckerSession(THEORY, 3, SETTINGS)
        self.assertEqual(session.call("check_entailment", '{"conclusion":"x*y=y*x"}'), "refuted_entail")
        conditional = session.call("check_entailment", '{"conclusion":"x*y=y*x", "assumptions":["x*y=y*x"]}')
        self.assertEqual(conditional, "proved")
        self.assertEqual(session.last_result["premises"][-1]["id"], "H1")
        last = session.call("check_entailment", '{"conclusion":"x*y=y*x"}')
        self.assertEqual(last, "refuted_entail")
        self.assertEqual(session.remaining, 0)

    def test_a_supplied_countermodel_is_checked_against_every_premise_and_conclusion(self):
        session = CheckerSession(THEORY, 5, SETTINGS)
        query = {"conclusion": "x*y=y*x", "table": [[0, 0], [1, 1]]}
        with patch.object(session.checker, "check", side_effect=AssertionError("submitted tables require no search")):
            valid = session.call("check_countermodel", json.dumps(query))
            self.assertEqual(valid, "refuted_countermodel")
            self.assertEqual(session.last_result["falsifying_assignment"], {"x": 0, "y": 1})
            wrong_base = session.call("check_countermodel", json.dumps({**query, "table": [[0, 0], [0, 0]]}))
            self.assertEqual(wrong_base, "invalid_countermodel")
            self.assertEqual(session.last_result["violated_premises"], ["A1"])
            wrong_extra = session.call("check_countermodel", json.dumps({**query, "assumptions": ["x*y=y*x"]}))
            self.assertEqual(wrong_extra, "invalid_countermodel")
            self.assertEqual(session.last_result["violated_premises"], ["H1"])
            not_false = session.call("check_countermodel", json.dumps({**query, "conclusion": "x*x=x"}))
            self.assertEqual(not_false, "invalid_countermodel")
            self.assertIn("satisfies the conclusion", session.last_result["detail"])

    def test_bad_requests_consume_quota_and_never_become_search_batches(self):
        bad = (
            {"conclusion": ["x=x", "y=y"]}, {"conclusion": "x=y=z"},
            {"conclusion": "x=x", "extra_query": "y=y"},
            {"conclusion": "x=x", "assumptions": ["x=x"]*4},
            {"conclusion": "x*y=y*x", "assumptions": ["a*b*c*d*e=a"]},
        )
        for query in bad:
            with self.subTest(query=query):
                session = CheckerSession(THEORY, 1, SETTINGS)
                with patch.object(session.checker, "check", side_effect=AssertionError("invalid input must not reach search")):
                    result = session.call("check_entailment", json.dumps(query))
                    self.assertEqual(result, "unresolved")
                    self.assertEqual(session.last_result["status"], "invalid_request")
                    self.assertEqual(session.remaining, 0)
                    self.assertEqual(session.call("check_entailment", '{"conclusion":"x=x"}'), "unresolved")
                    self.assertEqual(session.last_result["status"], "quota_exhausted")

    def test_table_shape_entries_and_size_are_bounded(self):
        for table in ([], [[0, 1]], [[0, 0], [0, 2]], [[False]], [[0.0]], [[0]*4]*4):
            with self.subTest(table=table):
                session = CheckerSession(THEORY, 1, SETTINGS)
                result = session.call("check_countermodel", json.dumps({"conclusion": "x*y=y*x", "table": table}))
                self.assertEqual(result, "invalid_countermodel")

    def test_unresolved_is_returned_without_a_false_label(self):
        session = CheckerSession(THEORY, 1, SETTINGS)
        unknown = EntailmentCheck(THEORY.axioms, parse_identity("x*y=y*x"), "unresolved", "bounded", detail="Search exhausted.")
        with patch.object(session.checker, "check", return_value=unknown):
            result = session.call("check_entailment", '{"conclusion":"x*y=y*x"}')
        self.assertEqual(result, "unresolved")
        self.assertIsNone(session.last_result["countermodel"])

    def test_quota_is_an_explicit_nonnegative_integer(self):
        self.assertEqual(ExplorationSettings(checker_quota=0).checker_quota, 0)
        for value in (-1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ExplorationSettings(checker_quota=value)


class NativeConversationTests(unittest.TestCase):
    def test_solver_evidence_never_enters_tool_messages(self):
        claim = parse_identity("(x*x)*y=x*y")
        problem = axioms_to_tptp_problem(tuple(a.formula for a in THEORY.axioms), formula_to_tptp(claim))
        false_claim = parse_identity("x*y=y*x")
        cases = (
            (EntailmentCheck(THEORY.axioms, claim, "proved", "cvc5",
                             prover_input=problem, prover_output="unsat"), "proved"),
            (EntailmentCheck(THEORY.axioms, claim, "proved", "vampire",
                             prover_input=problem, prover_output="% SZS status Theorem\nPRIVATE_PROOF_AND_STATISTICS"), "proved"),
            (EntailmentCheck(THEORY.axioms, false_claim, "refuted", "cvc5_countermodel",
                             countermodel=((0, 0), (1, 1))), "refuted_entail"),
            (EntailmentCheck(THEORY.axioms, claim, "unresolved", "cvc5_vampire",
                             prover_input=problem, prover_output="TIMEOUT", detail="PRIVATE_TIMEOUT_DIAGNOSTICS"), "unresolved"),
        )
        for evidence, expected in cases:
            with self.subTest(backend=evidence.backend, status=evidence.status):
                query = "x*y=y*x" if expected == "refuted_entail" else "(x*x)*y=x*y"
                responses = [tool_response("check_entailment", {"conclusion": query}), final_response()]
                with TemporaryDirectory() as directory, \
                        patch("equational.inference.openrouter.urlopen", side_effect=[BytesIO(json.dumps(r).encode()) for r in responses]), \
                        patch.object(Certifier, "check", return_value=evidence):
                    guide, calls = explore(THEORY, "model", ModelPolicy(), ExplorationSettings(checker_quota=1),
                                           OpenRouterClient("offline-key"), root=Path(directory), certification=SETTINGS)
                    self.assertTrue(guide.reusable)
                    self.assertEqual([m["content"] for m in calls[1].request.messages if m["role"] == "tool"], [expected])
                    saved = json.loads((Path(directory)/guide.artifact.origin["transcript"]).read_text())
                    self.assertEqual(saved["checks"][0]["response"], expected)
                    private = saved["checks"][0]["result"]
                    self.assertEqual(private["prover_output"], evidence.prover_output)
                    if expected == "refuted_entail":
                        self.assertEqual(private["countermodel"], [[0, 0], [1, 1]])
                        self.assertEqual(private["falsifying_assignment"], {"x": 0, "y": 1})

    def test_invalid_countermodel_feedback_contains_no_explanation(self):
        responses = [tool_response("check_countermodel", {"conclusion": "x*x=x", "table": [[0, 0], [1, 1]]}), final_response()]
        with patch("equational.inference.openrouter.urlopen", side_effect=[BytesIO(json.dumps(r).encode()) for r in responses]):
            guide, calls = explore(THEORY, "model", ModelPolicy(), ExplorationSettings(checker_quota=1),
                                   OpenRouterClient("offline-key"), certification=SETTINGS)
        self.assertTrue(guide.reusable)
        self.assertEqual(calls[1].request.messages[-1]["content"], "invalid_countermodel")

    def test_http_chat_entailment_then_countermodel_then_plain_guide(self):
        sent = []
        responses = [
            tool_response("check_entailment", {"conclusion": "(x*x)*y=x*y"}),
            tool_response("check_countermodel", {"conclusion": "x*y=y*x", "table": [[0, 0], [1, 1]]}, "call-2"),
            final_response(),
        ]
        for response in responses:
            response["usage"].update(prompt_tokens=1000, completion_tokens_details={"reasoning_tokens": 6})

        def http(request, **kwargs):
            body = json.loads(request.data)
            sent.append(body)
            self.assertEqual(list(Path(directory).rglob("*.md")), [])
            if len(sent) > 1:
                feedback = body["messages"][-1]["content"]
                self.assertEqual(feedback, "proved" if len(sent) == 2 else "refuted_countermodel")
            return BytesIO(json.dumps(responses[len(sent)-1]).encode())

        with TemporaryDirectory() as directory, patch("equational.inference.openrouter.urlopen", side_effect=http):
            guide, calls = explore(THEORY, "test/model", ModelPolicy(max_tokens=24), ExplorationSettings(checker_quota=2),
                                   OpenRouterClient("offline-key"), root=Path(directory), certification=SETTINGS)
            saved = json.loads((Path(directory)/guide.artifact.origin["transcript"]).read_text())
            session_root = Path(directory)/"responses"/"test%2Fmodel"/f"{THEORY.id}-exploration-0"
            self.assertEqual(Path(guide.artifact.origin["transcript"]),
                             session_root.relative_to(directory)/"audit"/"conversation.json")
            self.assertEqual(len(list((session_root/"audit").glob("exploration-*.json"))), 6)
            self.assertFalse((Path(directory)/"research").exists())
            self.assertEqual(list(Path(directory).glob("model-*")), [])
            self.assertEqual(saved["status"], "succeeded")
            self.assertEqual(saved["output_token_budget"], 24)
            self.assertEqual(saved["output_tokens_remaining"], 0)
            self.assertEqual(saved["checks_used"], 2)
            self.assertEqual(len(saved["checks"]), 2)
            self.assertIsNotNone(saved["checks"][0]["result"]["proof"])
            self.assertEqual(saved["checks"][1]["result"]["countermodel"], [[0, 0], [1, 1]])
            self.assertEqual([m["content"] for m in saved["messages"] if m["role"] == "tool"],
                             ["proved", "refuted_countermodel"])
            self.assertEqual(saved["messages"][-1]["content"], guide.notes)
            self.assertEqual(len(list(Path(directory).rglob("*.raw.json"))), 3)
            markdown_path = (Path(directory)/guide.artifact.origin["transcript"]).parent.parent / "conversation.md"
            self.assertEqual(list(Path(directory).rglob("*.md")), [markdown_path])
            markdown = markdown_path.read_text()
            self.assertIn("Tool response: `proved`", markdown)
            self.assertIn("Tool response: `refuted_countermodel`", markdown)
            self.assertIn("Private checker audit (not a model-facing message)", markdown)
            self.assertIn("Encrypted reasoning", markdown)
            self.assertNotIn("opaque-call-1", markdown)
            self.assertIn('A free-form guide with "quotes".', markdown)
        self.assertTrue(guide.reusable)
        self.assertEqual(len(calls), 3)
        self.assertEqual([body["max_tokens"] for body in sent], [24, 17, 10])
        self.assertEqual(guide.artifact.origin["output_tokens_remaining"], 0)
        self.assertEqual(sent[-1]["tool_choice"], "none")
        self.assertEqual(sent[1]["messages"][1], responses[0]["choices"][0]["message"])
        self.assertEqual(sent[-1]["messages"][3], responses[1]["choices"][0]["message"])
        self.assertEqual([m["tool_call_id"] for m in sent[-1]["messages"] if m["role"] == "tool"], ["call-1", "call-2"])
        self.assertEqual(len(guide.artifact.usage), 3)

    def test_unavailable_budget_stops_without_an_extra_call_or_checker_search(self):
        for usage, remaining, error in (
            (7, 0, "budget exhausted"),
            (None, None, "omitted completion token usage"),
            (8, -1, "exceeded"),
        ):
            response = tool_response("check_entailment", {"conclusion": "x=x"})
            response["usage"]["completion_tokens"] = usage
            with self.subTest(usage=usage), TemporaryDirectory() as directory, \
                    patch("equational.inference.openrouter.urlopen", return_value=BytesIO(json.dumps(response).encode())) as http, \
                    patch.object(Certifier, "check", side_effect=AssertionError("no budget for continuation")):
                guide, calls = explore(THEORY, "model", ModelPolicy(max_tokens=7), ExplorationSettings(checker_quota=2),
                                       OpenRouterClient("offline-key"), root=Path(directory), certification=SETTINGS)
                self.assertEqual(http.call_count, 1)
                self.assertEqual(len(calls), 1)
                self.assertFalse(guide.reusable)
                self.assertEqual(guide.notes, "")
                self.assertIn(error, guide.artifact.origin["error"])
                saved = json.loads((Path(directory)/guide.artifact.origin["transcript"]).read_text())
                self.assertEqual(saved["status"], "failed")
                self.assertEqual(saved["output_tokens_remaining"], remaining)
                self.assertEqual(saved["checks_used"], 0)
                markdown = ((Path(directory)/guide.artifact.origin["transcript"]).parent.parent / "conversation.md").read_text()
                self.assertIn("Status: `failed`", markdown)
                self.assertIn(error, markdown)

    def test_models_and_repetitions_keep_separate_session_directories(self):
        with TemporaryDirectory() as directory:
            transcripts = []
            for model in ("test/model", "test%2Fmodel"):
                for repetition in (0, 1):
                    with patch("equational.inference.openrouter.urlopen", return_value=BytesIO(json.dumps(final_response()).encode())):
                        guide, _ = explore(THEORY, model, ModelPolicy(max_tokens=10), ExplorationSettings(checker_quota=0),
                                           OpenRouterClient("offline-key"), root=Path(directory), repetition=repetition)
                    path = Path(directory)/guide.artifact.origin["transcript"]
                    transcripts.append(path)
                    saved = json.loads(path.read_text())
                    self.assertEqual((saved["model"], saved["repetition"]), (model, repetition))
                    self.assertTrue((path.parent/"exploration-001.json").is_file())
                    self.assertTrue((path.parent/"exploration-001.attempt-001.raw.json").is_file())
                    self.assertTrue((path.parent.parent/"conversation.md").is_file())
            self.assertEqual(len(set(transcripts)), 4)
            self.assertEqual(len(list(Path(directory).rglob("conversation.md"))), 4)

    def test_tool_free_guide_can_spend_the_entire_budget(self):
        with TemporaryDirectory() as directory, \
                patch("equational.inference.openrouter.urlopen", return_value=BytesIO(json.dumps(final_response()).encode())) as http:
            guide, calls = explore(THEORY, "model", ModelPolicy(max_tokens=10), ExplorationSettings(checker_quota=0),
                                   OpenRouterClient("offline-key"), root=Path(directory))
            markdown_path = (Path(directory)/guide.artifact.origin["transcript"]).parent.parent / "conversation.md"
            self.assertEqual(list(Path(directory).rglob("*.md")), [markdown_path])
            self.assertIn("Assistant response", markdown_path.read_text())
        self.assertTrue(guide.reusable)
        self.assertEqual(http.call_count, 1)
        self.assertEqual(calls[0].request.output_budget.limit, 10)
        self.assertEqual(guide.artifact.origin["output_tokens_remaining"], 0)

    def test_final_guide_truncated_at_remaining_budget_is_not_retried(self):
        final = final_response()
        final["choices"][0]["finish_reason"] = "length"
        responses = [tool_response("check_entailment", {"conclusion": "x=x"}), final]
        with TemporaryDirectory() as directory, \
                patch("equational.inference.openrouter.urlopen", side_effect=[BytesIO(json.dumps(r).encode()) for r in responses]) as http:
            guide, calls = explore(THEORY, "model", ModelPolicy(max_tokens=17), ExplorationSettings(checker_quota=2),
                                   OpenRouterClient("offline-key"), root=Path(directory), certification=SETTINGS)
            markdown = ((Path(directory)/guide.artifact.origin["transcript"]).parent.parent / "conversation.md").read_text()
            self.assertIn("Status: `failed`", markdown)
            self.assertIn('A free-form guide with "quotes".', markdown)
        self.assertEqual(http.call_count, 2)
        self.assertEqual([c.request.output_budget.limit for c in calls], [17, 10])
        self.assertFalse(guide.reusable)
        self.assertEqual(calls[-1].status, "truncated")
        self.assertEqual(guide.artifact.origin["output_tokens_remaining"], 0)

    def test_malformed_arguments_receive_feedback_and_consume_one_slot(self):
        responses = [tool_response("check_entailment", '{"conclusion":'), final_response()]
        with patch("equational.inference.openrouter.urlopen", side_effect=[BytesIO(json.dumps(r).encode()) for r in responses]), \
                patch.object(Certifier, "check", side_effect=AssertionError("malformed request must not search")):
            guide, calls = explore(THEORY, "model", ModelPolicy(), ExplorationSettings(checker_quota=1), OpenRouterClient("offline-key"), certification=SETTINGS)
        self.assertTrue(guide.reusable)
        feedback = calls[1].request.messages[-1]["content"]
        self.assertEqual(feedback, "unresolved")
        self.assertEqual(guide.artifact.origin["checks_used"], 1)

    def test_truncated_tool_calls_are_not_executed(self):
        response = tool_response("check_entailment", {"conclusion": "x=x"}, finish="length")
        with patch("equational.inference.openrouter.urlopen", return_value=BytesIO(json.dumps(response).encode())), \
                patch.object(Certifier, "check", side_effect=AssertionError("truncated request must not execute")):
            guide, calls = explore(THEORY, "model", ModelPolicy(), ExplorationSettings(checker_quota=1), OpenRouterClient("offline-key"), certification=SETTINGS)
        self.assertFalse(guide.reusable)
        self.assertEqual(calls[0].status, "truncated")
        self.assertEqual(guide.artifact.origin["checks_used"], 0)

    def test_calls_after_exhaustion_fail_without_extra_checks(self):
        responses = [tool_response("check_entailment", {"conclusion": "x=x"}),
                     tool_response("check_entailment", {"conclusion": "y=y"}, "call-2")]
        with patch("equational.inference.openrouter.urlopen", side_effect=[BytesIO(json.dumps(r).encode()) for r in responses]):
            guide, calls = explore(THEORY, "model", ModelPolicy(), ExplorationSettings(checker_quota=1), OpenRouterClient("offline-key"), certification=SETTINGS)
        self.assertFalse(guide.reusable)
        self.assertEqual(len(calls), 2)
        self.assertEqual(guide.artifact.origin["checks_used"], 1)
        self.assertIn("tools were disabled", guide.artifact.origin["error"])

    def test_transport_retries_do_not_spend_or_repeat_checker_calls(self):
        busy = HTTPError("https://offline.test", 429, "busy", {"Retry-After": "0"}, BytesIO(b'{"error":{"message":"busy"}}'))
        responses = [busy, BytesIO(json.dumps(tool_response("check_entailment", {"conclusion": "x=x"})).encode()),
                     BytesIO(json.dumps(final_response()).encode())]
        with patch("equational.inference.openrouter.urlopen", side_effect=responses) as http, patch("equational.inference.execution.sleep"):
            guide, calls = explore(THEORY, "model", ModelPolicy(max_tokens=17), ExplorationSettings(checker_quota=1), OpenRouterClient("offline-key"), certification=SETTINGS)
        self.assertTrue(guide.reusable)
        self.assertEqual([json.loads(call.args[0].data)["max_tokens"] for call in http.call_args_list], [17, 17, 10])
        self.assertEqual(len(calls[0].attempts), 2)
        self.assertEqual(guide.artifact.origin["checks_used"], 1)
        self.assertEqual(len(guide.artifact.usage), 3)

    def test_rate_limit_after_generated_output_does_not_reuse_the_budget(self):
        response = final_response()
        response["choices"][0].update(finish_reason="error", error={"code": 429, "message": "interrupted"})
        with patch("equational.inference.openrouter.urlopen", return_value=BytesIO(json.dumps(response).encode())) as http, \
                patch("equational.inference.execution.sleep") as sleep:
            guide, calls = explore(THEORY, "model", ModelPolicy(max_tokens=10), ExplorationSettings(checker_quota=0),
                                   OpenRouterClient("offline-key"))
        self.assertEqual(http.call_count, 1)
        sleep.assert_not_called()
        self.assertFalse(guide.reusable)
        self.assertEqual(len(calls[0].attempts), 1)
        self.assertEqual(guide.artifact.origin["output_tokens_remaining"], 0)


if __name__ == "__main__":
    unittest.main()
