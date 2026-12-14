import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from equational.evaluation.budgets import audit_receiver_budgets
from equational.exploration.guides import Guide
from equational.inference.policy import ModelPolicy
from equational.experiments_utility.config import Protocol
from equational.experiments_utility.structural import run_experiment
from tests.structural.test_structural import fixture, FakeClient


class BudgetTests(unittest.TestCase):
    def test_long_guide_keeps_full_output_budget_and_usage_is_audited(self):
        exam = fixture()
        guide = Guide("saved", exam.theory.id, 0, "notes "*3000)
        client = FakeClient((exam,))
        with TemporaryDirectory() as directory:
            root = Path(directory)/"run"
            run_experiment((exam,), explorers={}, receivers={"test": ModelPolicy(max_tokens=2000)},
                guides=(guide,), client=client, output=root, bank_id="test",
                protocol=Protocol(repetitions=1, guide_pairing="all", plots=False))
            rows = json.loads((root/"run.json").read_text())["predictions"]
        self.assertEqual(len(client.calls), 2*len(exam.questions))
        self.assertTrue(all(request.output_budget.limit == 2000 for _, request, _ in client.calls))
        for row in rows:
            self.assertEqual(row["budget"]["completion_limit"], 2000)
            row["usage"] = {"prompt_tokens": 5000, "completion_tokens": 2000}
        self.assertTrue(audit_receiver_budgets(rows)["verified"])
        guided = [r for r in rows if r["guide_id"] is not None]
        self.assertTrue(audit_receiver_budgets(guided)["verified"])
        guided[0]["usage"]["completion_tokens"] = 2001
        self.assertEqual(len(audit_receiver_budgets(rows)["mismatches"]), 1)
        guided[0]["usage"] = None
        audit = audit_receiver_budgets(rows)
        self.assertEqual(audit["missing_usage"], 1)
        self.assertFalse(audit["verified"])
