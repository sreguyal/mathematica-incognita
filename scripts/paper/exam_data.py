"""Adapt the export's trial and prediction tables to the completion-curve API."""

from collections import defaultdict
from csv import DictReader
from hashlib import sha256
from io import StringIO

from equational.evaluation.completion_curves import Answer, ExamRun, completion_curve, curve_grid

from common import read_json


def _verified_rows(data, checksums, filename):
    relative_path = f"future-utility/{filename}"
    expected = checksums.get(relative_path, {}).get("sha256")
    if not expected:
        raise ValueError(f"Missing SHA-256 for {relative_path} in manifest.json")
    content = (data / relative_path).read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {relative_path}")
    return DictReader(StringIO(content.decode("utf-8"), newline=""))


def _checked_answer(row, cap):
    question_id = row["question_id"]
    identity = f"trial {row['trial_id']}, question {question_id}"
    status, truth, prediction = row["status"], row["truth"], row["prediction"]
    labels = {"follows", "does_not_follow"}
    if (status not in {"valid", "invalid", "truncated"} or truth not in labels
            or (status == "valid" and prediction not in labels)):
        raise ValueError(f"Invalid answer label or status in {identity}")
    correct = status == "valid" and prediction == truth
    if row["correct"] != str(int(correct)):
        raise ValueError(f"Stored correctness disagrees with answer labels in {identity}")
    try:
        tokens = int(row["completion_tokens"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid completion token count in {identity}") from exc
    if not 0 <= tokens <= cap:
        raise ValueError(f"Completion token count outside 0 to {cap} in {identity}")
    return Answer(question_id, correct, status, tokens)


class ExamData:
    def __init__(self, data):
        manifest = read_json(data / "manifest.json")
        self.cohorts = manifest["results"]
        checksums = manifest.get("file_checksums", {})
        self.trials = {}
        for row in _verified_rows(data, checksums, "trials.csv"):
            trial_id = row["trial_id"]
            if not trial_id or trial_id in self.trials:
                raise ValueError(f"Missing or duplicate trial ID in trials.csv: {trial_id!r}")
            self.trials[trial_id] = row
        self.predictions = defaultdict(list)
        for row in _verified_rows(data, checksums, "predictions.csv"):
            trial_id = row["trial_id"]
            if trial_id not in self.trials:
                raise ValueError(f"Prediction refers to unknown trial {trial_id!r}")
            self.predictions[trial_id].append(row)

    def runs(self, study):
        cohort = self.cohorts[study]
        trial_ids = cohort["trial_ids"]
        if len(trial_ids) != cohort["exam_trials"] or len(set(trial_ids)) != len(trial_ids):
            raise ValueError(f"Unexpected trial membership for {study}")
        runs = [self._run(trial_id, study) for trial_id in trial_ids]
        if sum(len(run.answers) for run in runs) != cohort["predictions"]:
            raise ValueError(f"Unexpected prediction count for {study}")
        return runs

    def _run(self, trial_id, study):
        trial = self.trials[trial_id]
        rows = self.predictions[trial_id]
        question_ids = {row["question_id"] for row in rows}
        if (not rows or len(rows) != int(trial["questions"]) or len(question_ids) != len(rows)
                or not all(question_ids)):
            raise ValueError(f"Missing or duplicate predictions in trial {trial_id}")
        cap = int(trial["completion_cap"])
        if cap <= 0:
            raise ValueError(f"Invalid completion cap in trial {trial_id}")

        condition = trial["condition"]
        if study == "figure-2":
            condition = trial["guide_author"] or "baseline"
        elif study != "figure-s3" and condition == "explore":
            condition = "guided"

        return ExamRun(
            run_id=trial_id,
            model=trial["receiver"],
            theory_id=trial["theory_id"],
            theory=trial["theory"],
            condition=condition,
            repetition=int(trial["repetition"]),
            guide_id=trial["guide_id"] or None,
            cap=cap,
            answers=tuple(_checked_answer(row, cap) for row in rows),
        )


def trial_curves(runs, *, extra_thresholds=()):
    thresholds = sorted(set(curve_grid(runs)).union(extra_thresholds))
    for run in runs:
        for threshold, fraction in zip(thresholds, completion_curve(run, thresholds)):
            yield dict(trial_id=run.run_id, threshold=threshold, fraction_correct=fraction)
