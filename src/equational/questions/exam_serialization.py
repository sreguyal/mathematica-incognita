"""Serialize, validate, and publish frozen question banks."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from equational.certification.artifacts import entailment_from_record
from equational.certification.certifier import OFFLINE_CERTIFICATION
from equational.persistence import digest, freeze, write_json
from equational.questions.exam import Exam
from equational.questions.question_objects import DERIVED_STRUCTURE_TAGS, SUBJECTS, Question, candidate_from_record
from equational.theories.records import Theory, theory_record


def _exam_markdown(exam):
    questions = "\n\n".join(
        f"### Question {index}\n\n{question.candidate.text}"
        for index, question in enumerate(exam.questions, 1)
    )
    return (f"# Algebra exam: {exam.theory.name}\n\n## Theory\n\n{exam.theory.text}\n\n"
            "## Instructions\n\nDetermine whether each proposed identity holds under its displayed assumptions.\n\n"
            f"## Questions\n\n{questions}\n")


def _answer_key_markdown(exams):
    sections = ["# Private answer key", "", "Question numbers match each public `exam.md`."]
    for exam_number, exam in enumerate(exams, 1):
        sections.extend(("", f"## Exam {exam_number}: {exam.theory.name}"))
        for question_number, question in enumerate(exam.questions, 1):
            sections.extend(("", f"### Question {question_number}", "",
                             f"- ID: `{question.candidate.id_for(exam.theory)}`",
                             f"- Subject: `{question.candidate.family}`",
                             f"- Answer: `{question.answer}`",
                             f"- Certificate: `{question.evidence.backend}`"))
            if question.candidate.category_tag:
                sections.append(f"- Category tag: `{question.candidate.category_tag}`")
    return "\n".join(sections) + "\n"


def write_exam_bank(directory, exams, *, settings=None, certification=OFFLINE_CERTIFICATION, diagnostics=(), source=None):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    record = {"format_version": 1, "artifact_type": "structural_exam_bank",
              "settings": asdict(settings) if settings is not None else {},
              "certification": asdict(certification), "source": source,
              "diagnostics": list(diagnostics), "exams": [
                  {"theory": theory_record(e.theory), "families": e.families, "questions": [
                      {"id": q.candidate.id_for(e.theory), "track": q.track, "candidate": asdict(q.candidate),
                       "evidence": asdict(q.evidence), "provenance": q.provenance} for q in e.questions]} for e in exams]}
    record["bank_id"] = digest(record)
    write_json(root / "bank.json", record)
    public = []
    for i, exam in enumerate(exams, 1):
        folder = root / "public" / f"theory-{i:03d}"
        folder.mkdir(parents=True)
        (folder / "theory.md").write_text(exam.theory.text + "\n", encoding="utf-8")
        (folder / "exam.md").write_text(_exam_markdown(exam), encoding="utf-8")
        questions = []
        for question in exam.questions:
            questions.append({"id": question.candidate.id_for(exam.theory), "text": question.candidate.text})
        public.append({"theory_id": exam.theory.id, "theory": exam.theory.text, "questions": questions})
    write_json(root / "public" / "questions.json", public)
    (root / "answer_key.md").write_text(_answer_key_markdown(exams), encoding="utf-8")
    families = tuple(dict.fromkeys(f for e in exams for f in e.families)) or tuple(
        dict.fromkeys(f for d in diagnostics for f in d.get("families", SUBJECTS))) or SUBJECTS
    lines = ["# Structural question bank", "", "Only public/ is intended for examinees.", "",
             "| Theory | Admitted | " + " | ".join(families) + " |",
             "|---|---|" + "---:|"*len(families)]
    for d in diagnostics:
        lines.append(f"| {d['theory']['name']} | {d['admitted']} | " + " | ".join(str(d['counts'].get(f, 0)) for f in families) + " |")
    lines.extend(("", "Private scoring tracks: deduction (proved claims) and refutation (checked countermodels).",
                  "Binary judgments do not demonstrate that the receiver constructed or used a witness.", ""))
    for i, exam in enumerate(exams, 1):
        d = next((d for d in diagnostics if d["theory"]["id"] == exam.theory.id), {})
        lines.extend((f"### {exam.theory.name}", "", "| Subject | Deduction | Refutation |", "|---|---:|---:|"))
        for subject in exam.families:
            counts = Counter(q.track for q in exam.questions if q.candidate.family == subject)
            lines.append(f"| {subject} | {counts['deduction']} | {counts['refutation']} |")
        lines.append("")
        if "derived_structure" in exam.families:
            lines.extend(("Derived structure tags share one question quota and label balance.", "",
                          "| Category tag | Deduction | Refutation |", "|---|---:|---:|"))
            for tag in DERIVED_STRUCTURE_TAGS:
                counts = Counter(q.track for q in exam.questions
                                 if q.candidate.family == "derived_structure"
                                 and q.candidate.category_tag == tag)
                lines.append(f"| {tag} | {counts['deduction']} | {counts['refutation']} |")
            lines.append("")
        if "known_resource_coverage" in d:
            coverage = d["known_resource_coverage"]
            lines.append(f"{exam.theory.name}: {len(coverage['models'])} known nonisomorphic model resources; "
                         f"{len(coverage['lemmas'])} known lemma resources. Shortfalls: {d['shortfalls']}.")
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root / "bank.json"


def read_exam_bank(path):
    path = Path(path)
    path = path / "bank.json" if path.is_dir() else path
    record = json.loads(path.read_text(encoding="utf-8"))
    body = {k: v for k, v in record.items() if k != "bank_id"}
    if (record.get("artifact_type") != "structural_exam_bank" or record.get("format_version") != 1
            or record.get("bank_id") != digest(body)):
        raise ValueError("invalid structural bank format or content hash")
    exams = []
    for raw in record["exams"]:
        theory = Theory(raw["theory"]["name"], freeze(raw["theory"]["formulas"]))
        if raw["theory"]["id"] != theory.id:
            raise ValueError("bank theory identity mismatch")
        questions = []
        for row in raw["questions"]:
            q = Question(candidate_from_record(row["candidate"]), entailment_from_record(row["evidence"]), row.get("provenance", {}))
            if row["id"] != q.candidate.id_for(theory) or row.get("track", q.track) != q.track:
                raise ValueError("bank question identity mismatch")
            questions.append(q)
        exams.append(Exam(theory, tuple(questions), tuple(raw.get("families", SUBJECTS))))
    if len({e.theory.id for e in exams}) != len(exams):
        raise ValueError("bank repeats a theory")
    return tuple(exams), record
