import sys
import unittest
from pathlib import Path
from unittest.mock import patch


class UsefulnessPacketTests(unittest.TestCase):
    def test_prior_feedback_uses_transcript_replies(self):
        scripts = Path(__file__).resolve().parents[2] / "scripts" / "paper"
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            from judge_query_usefulness import make_packet

        calls = []
        tool_calls = []
        replies = []
        prior = (
            ("check_entailment", "{}", "invalid_request", "unresolved"),
            ("check_countermodel", "{}", "invalid_request", "invalid_countermodel"),
            ("check_entailment", '{"conclusion":"x = y"}', "refuted", "refuted_entail"),
        )
        for index, (tool, arguments, status, reply) in enumerate(prior, 1):
            call_id = f"call-{index}"
            calls.append(dict(call_id=call_id, index=index, tool_call_id=call_id,
                              tool=tool, arguments=arguments, status=status,
                              valid_request=status != "invalid_request"))
            tool_calls.append(dict(id=call_id, function=dict(name=tool, arguments=arguments)))
            replies.append(dict(role="tool", tool_call_id=call_id, content=reply))

        arguments = '{"conclusion":"x * x = x"}'
        target = dict(call_id="target", index=4, tool_call_id="target", tool="check_entailment",
                      arguments=arguments, valid_request=True)
        transcript = {
            "artifact": {"theory": "A1: x * y = y * x"},
            "messages": [
                dict(role="assistant", tool_calls=tool_calls),
                *replies,
                dict(role="assistant", tool_calls=[dict(id="target", function=dict(
                    name=target["tool"], arguments=arguments))]),
            ],
        }

        packet = make_packet("Q00001", transcript, target, [*calls, target])

        self.assertEqual([call["result"] for call in packet["prior_calls"]],
                         ["unresolved", "invalid_countermodel", "refuted_entail"])
