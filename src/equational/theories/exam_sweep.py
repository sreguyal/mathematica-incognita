"""Generate checkpointed exams and screen them while generation continues."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import sleep

from equational.inference.openrouter import OpenRouterClient
from equational.inference.policy import ModelPolicy
from equational.persistence import digest, write_json
from equational.questions.exam_serialization import read_exam_bank
from equational.theories.difficulty_screen import DEFAULT_MODEL, DEFAULT_POLICY, screen_exam_bank


def generate_and_screen(input_path, *, output, config, model=DEFAULT_MODEL,
                        policy=DEFAULT_POLICY, minimum_questions=32, client=None):
    """Save each exam before screening it, with one global screening worker cap.

    Generation runs in a separate process. Screening handles one checkpoint at
    a time, using up to policy.concurrency requests for its questions. Completed
    checkpoints and screening reports survive interruption; existing output
    directories are refused to avoid accidental regeneration or duplicate calls.
    """
    if not hasattr(os, "killpg"):
        raise ValueError("The bulk exam sweep requires POSIX process control")
    if type(minimum_questions) is not int or minimum_questions < 1:
        raise ValueError("minimum_questions must be a positive integer")
    input_path, config = Path(input_path).resolve(), Path(config).resolve()
    if not input_path.is_file() or not config.is_file():
        raise ValueError("input and config must be existing files")
    root = Path(output).resolve()
    if root.exists():
        raise ValueError("output directory must be new")
    # Check credentials before starting a long generation job. This makes no
    # model requests; undersized exams still consume no API calls.
    if client is None:
        client = OpenRouterClient.from_env(timeout_seconds=300)
    root.mkdir(parents=True)
    command = [sys.executable, "-u", "-m", "equational", "write-exams",
               "--input", str(input_path), "--config", str(config),
               "--output", str(root / "bank")]
    report = {
        "format_version": 1, "artifact_type": "exam_generation_and_screening",
        "status": "running", "generation_command": command,
        "model": model, "policy": asdict(policy), "minimum_questions": minimum_questions,
        "rows": [], "qualifying_theory_ids": [],
    }

    def save():
        report["qualifying_theory_ids"] = [r["theory_id"] for r in report["rows"]
                                           if r.get("qualifies")]
        write_json(root / "summary.json", report)

    seen = set()
    generation = None
    try:
        with (root / "generation.log").open("x") as log:
            generation = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL, start_new_session=True)
        report["generation_pid"] = generation.pid
        save()
        while True:
            returncode = generation.poll()
            if returncode not in (None, 0):
                raise RuntimeError(f"Exam generation exited with code {returncode}; see generation.log")
            # bank.json is published atomically. A partially written checkpoint
            # directory is invisible until its complete bank.json is present.
            pending = sorted(p for p in (root / "bank-checkpoints").glob("*/bank.json")
                             if p.parent.name not in seen)
            for path in pending:
                if generation.poll() not in (None, 0):
                    raise RuntimeError("Exam generation failed; see generation.log")
                exams, bank = read_exam_bank(path)
                if len(bank["diagnostics"]) != 1 or len(exams) > 1:
                    raise ValueError(f"Expected one theory per checkpoint: {path}")
                theory = bank["diagnostics"][0]["theory"]
                row = {"theory": theory["name"], "theory_id": theory["id"],
                       "status": "screening" if exams else "generation_rejected",
                       "qualifies": None if exams else False,
                       "checkpoint": str(path.relative_to(root))}
                report["rows"].append(row)
                save()
                if exams:
                    print(f"Screening {theory['name']}: {len(exams[0].questions)} questions", flush=True)
                    result = screen_exam_bank(
                        path, output=root / "screens" / theory["id"], client=client,
                        model=model, policy=policy, minimum_questions=minimum_questions)
                    row.update(result["rows"][0])
                    row["screen_report"] = f"screens/{theory['id']}/summary.json"
                    print(f"{theory['name']}: {row['status']}; qualifies={row['qualifies']}", flush=True)
                seen.add(path.parent.name)
                save()
            # Only stop on an exit observed before scanning, so a checkpoint
            # published between the scan and process exit cannot be missed.
            if returncode == 0:
                break
            sleep(1)

        _, bank = read_exam_bank(root / "bank")
        expected = {d["theory"]["id"] for d in bank["diagnostics"]}
        if {r["theory_id"] for r in report["rows"]} != expected:
            raise RuntimeError("Generation completed without all theory checkpoints")
        selected = set(report["qualifying_theory_ids"])
        subset = {key: value for key, value in bank.items() if key != "bank_id"}
        subset["exams"] = [e for e in bank["exams"] if e["theory"]["id"] in selected]
        subset["diagnostics"] = [d for d in bank["diagnostics"] if d["theory"]["id"] in selected]
        subset["difficulty_screen"] = {"source_bank_id": bank["bank_id"], "report": "summary.json"}
        subset["bank_id"] = digest(subset)
        write_json(root / "selected-bank.json", subset)
        report["status"] = ("incomplete" if any(r["status"] == "incomplete_transport"
                                               for r in report["rows"]) else "completed")
        save()
        return report
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=str(exc))
        save()
        raise
    finally:
        if generation is not None and generation.poll() is None:
            # Terminate Vampire descendants too when stopping generation.
            try:
                os.killpg(generation.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                generation.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(generation.pid, signal.SIGKILL)
                generation.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Theory JSON/YAML in the desired order")
    parser.add_argument("--output", required=True, help="New sweep directory")
    parser.add_argument("--config", default="configs/phases/structural-exams.yaml")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_POLICY.max_tokens)
    parser.add_argument("--reasoning", default=DEFAULT_POLICY.reasoning)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_POLICY.concurrency)
    parser.add_argument("--minimum-questions", type=int, default=32)
    args = parser.parse_args(argv)
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    policy = ModelPolicy(max_tokens=args.max_tokens, reasoning=args.reasoning, concurrency=args.concurrency)
    report = generate_and_screen(args.input, output=args.output, config=args.config,
                                 model=args.model, policy=policy, minimum_questions=args.minimum_questions)
    print(f"{report['status']}: {len(report['qualifying_theory_ids'])} theories qualify")
    print(f"Qualifying bank: {Path(args.output) / 'selected-bank.json'}")
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
