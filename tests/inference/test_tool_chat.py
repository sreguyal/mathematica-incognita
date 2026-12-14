"""Native OpenRouter chat/tool payloads, without network requests."""

from copy import deepcopy
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from equational.inference.openrouter import OpenRouterClient
from equational.inference.openrouter import OpenRouterError
from equational.inference.records import BudgetUnit
from equational.inference.records import ModelRequest
from equational.inference.records import OutputBudget
from equational.inference.records import RequestKind


TOOL = {"type": "function", "function": {"name": "check", "description": "Check a statement.",
        "parameters": {"type": "object", "properties": {"statement": {"type": "string"}}, "required": ["statement"]}}}
CALL = {"id": "call-1", "type": "function", "function": {"name": "check", "arguments": '{"statement":"claim"}'}}


def request():
    return ModelRequest(RequestKind.CHEATSHEET, "Explore.", OutputBudget(256, BudgetUnit.TOKENS),
                        messages=({"role": "user", "content": "Explore."},), tools=(TOOL,), tool_choice="auto")


def response(message, finish="tool_calls"):
    return {"id": "generation", "model": "resolved/model", "provider": "test",
            "choices": [{"message": message, "finish_reason": finish}], "usage": {"cost": .02, "completion_tokens": 8}}


class ToolChatTests(unittest.TestCase):
    def test_native_messages_tools_and_reasoning_are_preserved_across_calls(self):
        message = {"role": "assistant", "content": None, "tool_calls": [CALL],
                   "reasoning_details": [{"type": "reasoning.encrypted", "data": "opaque", "signature": "unchanged"}],
                   "reasoning": "A provider reasoning field"}
        client = OpenRouterClient("offline-key")
        with patch("equational.inference.openrouter.urlopen") as http:
            http.return_value.__enter__.return_value.read.return_value = json.dumps(response(message)).encode()
            first = client.complete(request(), model="test/model")
            payload = json.loads(http.call_args.args[0].data)
            self.assertEqual(payload["messages"], list(request().messages))
            self.assertEqual(payload["tools"], [TOOL])
            self.assertNotIn("parallel_tool_calls", payload)
            self.assertEqual(payload["max_tokens"], 256)
            self.assertNotIn("max_completion_tokens", payload)
            self.assertEqual(payload["provider"], {"require_parameters": True})
            self.assertEqual(first.content, "")
            self.assertEqual(first.tool_calls, (CALL,))
            self.assertEqual(first.assistant_message, message)
            followup = replace(request(), messages=(*request().messages, first.assistant_message,
                               {"role": "tool", "tool_call_id": "call-1", "content": '{"status":"proved"}'}), tool_choice="none")
            http.return_value.__enter__.return_value.read.return_value = json.dumps(
                response({"role": "assistant", "content": "Final guide."}, "stop")).encode()
            final = client.complete(followup, model="test/model")
            continued = json.loads(http.call_args.args[0].data)
        self.assertEqual(continued["messages"][1], message)
        self.assertEqual(continued["messages"][2]["tool_call_id"], "call-1")
        self.assertEqual(continued["tool_choice"], "none")
        self.assertEqual(continued["tools"], [TOOL])
        self.assertEqual(final.content, "Final guide.")

    def test_malformed_envelopes_retain_billed_usage(self):
        for bad in ("not a list", [{"id": "missing-function"}], [CALL, CALL],
                    [{**CALL, "function": {"name": "check", "arguments": {}}}]):
            with self.subTest(bad=bad), patch("equational.inference.openrouter.urlopen") as http:
                http.return_value.__enter__.return_value.read.return_value = json.dumps(
                    response({"content": None, "tool_calls": bad})).encode()
                with self.assertRaises(OpenRouterError) as raised:
                    OpenRouterClient("offline-key").complete(request(), model="test/model")
            self.assertEqual(raised.exception.completion.usage.cost, .02)

    def test_argument_syntax_is_left_to_the_checker_not_the_transport(self):
        call = deepcopy(CALL)
        call["function"]["arguments"] = '{"statement":'
        with patch("equational.inference.openrouter.urlopen") as http:
            http.return_value.__enter__.return_value.read.return_value = json.dumps(
                response({"content": None, "tool_calls": [call]})).encode()
            result = OpenRouterClient("offline-key").complete(request(), model="test/model")
        self.assertEqual(result.tool_calls[0]["function"]["arguments"], '{"statement":')

    def test_disabled_or_unoffered_tools_are_rejected_without_losing_usage(self):
        for req in (replace(request(), tool_choice="none"), replace(request(), tools=(), tool_choice=None)):
            with self.subTest(request=req), patch("equational.inference.openrouter.urlopen") as http:
                http.return_value.__enter__.return_value.read.return_value = json.dumps(
                    response({"content": "I will call it anyway", "tool_calls": [CALL]})).encode()
                with self.assertRaisesRegex(OpenRouterError, "tools were disabled") as raised:
                    OpenRouterClient("offline-key").complete(req, model="test/model")
            self.assertEqual(raised.exception.completion.usage.cost, .02)


if __name__ == "__main__":
    unittest.main()
