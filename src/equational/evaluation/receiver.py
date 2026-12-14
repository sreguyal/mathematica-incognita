"""Independent receiver tasks and per-question persistence."""
from dataclasses import asdict

from equational.inference.calls import call_model
from equational.inference.execution import normal_completion
from equational.inference.records import RequestKind
from equational.persistence import digest, write_json
from .answers import prediction, strict_format_valid
from .prompts import answer_prompt

def evaluate_question(exam, index, guide, receiver, policy, *, client, root,
                      max_attempts=3, repetition=0):
    """Answer one frozen question with an optional guide, without comparisons."""
    if type(repetition) is not int or repetition < 0:
        raise ValueError("repetition must be a nonnegative integer")
    if guide is not None and not guide.reusable:
        raise ValueError("guided answering requires a usable exploration document")
    question = exam.questions[index]
    label, error, outcome = None, None, None
    status = "valid"
    budget = {"total_tokens": policy.max_tokens, "completion_limit": policy.max_tokens}
    session = (f"{exam.theory.id}-baseline-{repetition}" if guide is None
               else f"{exam.theory.id}-guide-{guide.id}")
    stage = "baseline" if guide is None else "assisted"
    prompt = answer_prompt(exam.theory, question.candidate, guide.notes if guide else None)
    outcome = call_model(client, receiver, policy, max_attempts, root, session, stage, prompt,
                    RequestKind.BASELINE_ANSWER if guide is None else RequestKind.ASSISTED_ANSWER, index)
    if normal_completion(outcome):
        try:
            label = prediction(outcome.completion.content)
        except ValueError as exc:
            status, error = "invalid", str(exc)
    else:
        status, error = ("truncated" if outcome.status == "truncated" else "unresolved"), outcome.error
    row = {"receiver": receiver, "guide_id": guide.id if guide else None,
           "theory": exam.theory.name, "repetition": repetition,
           "condition": "guided" if guide else "baseline",
           "theory_id": exam.theory.id, "question_id": question.candidate.id_for(exam.theory),
           "track": question.track, "subject": question.candidate.family,
           "prediction": label, "truth": question.answer,
           "correct": None if status == "unresolved" else status == "valid" and label == question.answer,
           "status": status, "error": error}
    row["budget"] = budget
    row["usage"] = asdict(outcome.completion.usage) if outcome and outcome.completion else None
    row['original'] = {k: row[k] for k in ('prediction', 'correct', 'status', 'error')}
    row['original']['strict_format_valid'] = (
        strict_format_valid(outcome.completion.content) if outcome and outcome.completion else None)
    write_json(root / "exams" / "audit" / "predictions"
               / f"{digest((receiver, row['guide_id'], row['theory_id'], repetition, row['question_id']))}.json", row)
    return row, [outcome] if outcome is not None else []
