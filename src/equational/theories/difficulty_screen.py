"""Keep frozen exams with baseline accuracy below 60%; stop once above 60%."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
from random import Random

from equational.evaluation.budgets import audit_receiver_budgets
from equational.evaluation.receiver import evaluate_question
from equational.inference.execution import ExecutionSettings
from equational.inference.openrouter import OpenRouterClient
from equational.inference.policy import ModelPolicy
from equational.inference.usage import usage_record
from equational.persistence import digest, write_json
from equational.questions.exam import Exam
from equational.questions.exam_serialization import read_exam_bank


DEFAULT_MODEL = "openai/gpt-5.6-sol"
DEFAULT_POLICY = ModelPolicy(max_tokens=2000, reasoning="medium", concurrency=16)


@dataclass
class _Screen:
    exam: Exam
    order: list[int]
    minimum_questions: int = 32
    submitted: int = 0
    pending: int = 0
    rows: list[dict] = field(default_factory=list)
    calls: list = field(default_factory=list)

    @property
    def correct(self):
        return sum(row["correct"] is True for row in self.rows)

    @property
    def cutoff(self):
        # Integer arithmetic keeps an exact 60% score below the stopping point.
        return len(self.order) * 3 // 5 + 1

    @property
    def can_submit(self):
        # Reserve one possible correct answer for each in-flight request. At the
        # cutoff, all requests have finished and no unnecessary ones were sent.
        return (len(self.order) >= self.minimum_questions
                and self.submitted < len(self.order)
                and self.correct + self.pending < self.cutoff)

    def record(self):
        n = len(self.order)
        unresolved = sum(row["correct"] is None for row in self.rows)
        accuracy = self.correct / n if len(self.rows) == n and not unresolved else None
        if n < self.minimum_questions:
            status, qualifies = "too_few_questions", False
        elif self.correct >= self.cutoff:
            status, qualifies = "stopped_above_threshold", False
        elif len(self.rows) < n:
            status, qualifies = "running", None
        elif unresolved:
            status, qualifies = "incomplete_transport", None
        else:
            status, qualifies = "completed", self.correct * 5 < n * 3
        return {
            "theory": self.exam.theory.name, "theory_id": self.exam.theory.id,
            "status": status, "qualifies": qualifies, "questions": n,
            "answers_saved": len(self.rows), "submitted": self.submitted,
            "inflight": self.pending, "unsubmitted": n - self.submitted,
            "correct": self.correct, "stop_at_correct": self.cutoff,
            "accuracy": accuracy, "accuracy_lower_bound": self.correct / n,
            "accuracy_upper_bound": (self.correct + n - len(self.rows) + unresolved) / n,
            "unresolved": unresolved,
            "truncated": sum(row["status"] == "truncated" for row in self.rows),
            "invalid": sum(row["status"] == "invalid" for row in self.rows),
            "usage": usage_record(self.calls),
        }


def screen_exam_bank(path, *, output, client=None, model=DEFAULT_MODEL,
                     policy=DEFAULT_POLICY, seed=0, max_attempts=3, minimum_questions=32):
    """Screen a bank using independent, unguided answers and preserve its exams.

    Exams below minimum_questions are rejected without model calls. Admission
    requires a fully scored exam with accuracy strictly below 60%.
    A theory is rejected early only when correct answers exceed 60% of its full
    exam, even if every remaining answer were wrong. Transport failures stay
    unknown; invalid and truncated responses count as incorrect. This uses
    standard requests so unsent work can stop at the threshold.
    """
    exams, bank = read_exam_bank(path)
    if not exams:
        raise ValueError("difficulty screening needs a nonempty exam bank")
    if type(seed) is not int:
        raise ValueError("screen seed must be an integer")
    if type(minimum_questions) is not int or minimum_questions < 1:
        raise ValueError("minimum_questions must be a positive integer")
    ExecutionSettings(max_attempts=max_attempts)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    states = []
    for exam in exams:
        order = list(range(len(exam.questions)))
        Random(seed).shuffle(order)
        states.append(_Screen(exam, order, minimum_questions=minimum_questions))
    plan = {
        "bank_id": bank["bank_id"], "model": model, "policy": asdict(policy),
        "seed": seed, "max_attempts": max_attempts, "minimum_questions": minimum_questions,
        "keep_if": "questions >= minimum_questions and complete exam accuracy < 0.60",
        "stop_if": "correct answers / full exam size > 0.60",
        "question_order": {s.exam.theory.id: s.order for s in states},
    }
    write_json(root / "plan.json", plan)

    def save(status):
        rows = [s.record() for s in states]
        predictions = [row for s in states for row in s.rows]
        report = {
            "format_version": 1, "artifact_type": "theory_difficulty_screen",
            "status": status, "plan": plan, "rows": rows,
            "qualifying_theory_ids": [r["theory_id"] for r in rows if r["qualifies"]],
            "predictions": predictions,
            "usage": usage_record([call for s in states for call in s.calls]),
            "receiver_budget_audit": audit_receiver_budgets(predictions),
        }
        write_json(root / "summary.json", report)
        return report

    save("running")
    if client is None and any(s.can_submit for s in states):
        client = OpenRouterClient.from_env(timeout_seconds=300)
    with ThreadPoolExecutor(max_workers=policy.concurrency) as pool:
        pending = {}
        while True:
            # Share the global worker cap across ready theories.
            while len(pending) < policy.concurrency:
                launched = False
                for state in states:
                    if not state.can_submit:
                        continue
                    index = state.order[state.submitted]
                    state.submitted += 1
                    state.pending += 1
                    future = pool.submit(evaluate_question, state.exam, index, None, model, policy,
                                         client=client, root=root, max_attempts=max_attempts)
                    pending[future] = state
                    launched = True
                    if len(pending) == policy.concurrency:
                        break
                if not launched:
                    break
            save("running")
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                state = pending.pop(future)
                state.pending -= 1
                row, calls = future.result()
                state.rows.append(row)
                state.calls.extend(calls)

    incomplete = any(s.record()["status"] == "incomplete_transport" for s in states)
    report = save("incomplete" if incomplete else "completed")
    if report["receiver_budget_audit"]["mismatches"]:
        save("invalid_usage")
        raise RuntimeError("receiver completion usage exceeded the screening cap; see summary.json")

    # Keep the original questions, certificates and generation metadata. A new
    # content hash identifies this subset; no questions are regenerated.
    selected = set(report["qualifying_theory_ids"])
    subset = {key: value for key, value in bank.items() if key != "bank_id"}
    subset["exams"] = [exam for exam in bank["exams"] if exam["theory"]["id"] in selected]
    subset["diagnostics"] = [row for row in bank.get("diagnostics", [])
                             if row["theory"]["id"] in selected]
    subset["difficulty_screen"] = {"source_bank_id": bank["bank_id"], "report": "summary.json"}
    subset["bank_id"] = digest(subset)
    write_json(root / "selected-bank.json", subset)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Frozen bank.json or its directory")
    parser.add_argument("--output", required=True, help="New directory for screening results")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_POLICY.max_tokens)
    parser.add_argument("--reasoning", default=DEFAULT_POLICY.reasoning)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_POLICY.concurrency)
    parser.add_argument("--minimum-questions", type=int, default=32,
                        help="Skip shorter exams without model calls (default: 32)")
    args = parser.parse_args(argv)
    policy = ModelPolicy(max_tokens=args.max_tokens, reasoning=args.reasoning, concurrency=args.concurrency)
    if args.minimum_questions < 1:
        parser.error("--minimum-questions must be positive")
    if Path(args.output).exists():
        parser.error("--output must be a new directory")
    report = screen_exam_bank(args.input, output=args.output, model=args.model, policy=policy,
                              minimum_questions=args.minimum_questions)
    print(f"{report['status']}: {len(report['qualifying_theory_ids'])}/{len(report['rows'])} theories qualify")
    print(f"Results: {Path(args.output) / 'summary.json'}")
    print(f"Qualifying exams: {Path(args.output) / 'selected-bank.json'}")
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
