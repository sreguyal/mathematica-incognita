"""Add screened theories to a study and advance independent theory/model runs."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from time import sleep

import yaml

from equational.commands import run_explore_evaluation
from equational.persistence import digest, write_json
from equational.questions.exam_serialization import read_exam_bank


@contextmanager
def _lock(path):
    try:
        import fcntl
    except ImportError:
        raise ValueError("Study updates and bulk runs require POSIX file locking") from None
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another process holds {path}") from None
        yield


def _read(path):
    return json.loads(path.read_text())


def initialize(root, config):
    root = Path(root)
    settings = yaml.safe_load(Path(config).read_text())
    models = list(settings["receivers"])
    if set(settings["explorers"]) != set(models) or settings.get("guides"):
        raise ValueError("study needs matching explorer/receiver panels and fresh guides")
    if settings.get("protocol", {}).get("guide_pairing", "own_model") != "own_model":
        raise ValueError("study runs pair each model with its own guides")
    entries = []
    for model in models:
        slug = model.replace("/", "--")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", slug):
            raise ValueError(f"Unsupported model path: {model}")
        entries.append({"model": model, "slug": slug, "config": f"configs/{slug}.yaml"})
    if len({e["slug"] for e in entries}) != len(entries):
        raise ValueError("model paths collide")
    root.mkdir(parents=True, exist_ok=False)
    (root / "configs").mkdir()
    (root / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    for entry in entries:
        model = entry["model"]
        single = {**settings, "explorers": {model: settings["explorers"][model]},
                  "receivers": {model: settings["receivers"][model]}}
        if "batch_providers" in single:
            single["batch_providers"] = {m: p for m, p in single["batch_providers"].items() if m == model}
        if "service_tiers" in single:
            single["service_tiers"] = {m: tier for m, tier in single["service_tiers"].items() if m == model}
        (root / entry["config"]).write_text(yaml.safe_dump(single, sort_keys=False))
        entry["config_hash"] = digest(single)
    write_json(root / "study.json", {"format_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "answer_mode": settings.get("answer_mode", "standard"), "models": entries, "theories": []})


def add_theories(root, screen_root, names):
    """Register only requested, qualifying theories; leave existing runs intact."""
    root, screen_root = Path(root), Path(screen_root)
    if not names or len(names) != len(set(names)):
        raise ValueError("supply distinct theory names")
    available = {}
    for path in (screen_root / "screens").glob("*/selected-bank.json"):
        exams, bank = read_exam_bank(path)
        for exam in exams:
            if exam.theory.name in available:
                raise ValueError(f"Multiple screened banks for {exam.theory.name}")
            available[exam.theory.name] = (path, exam, bank)
    missing = set(names) - set(available)
    if missing:
        raise ValueError(f"No qualifying saved bank for: {sorted(missing)}")
    with _lock(root / ".study.lock"):
        study = _read(root / "study.json")
        existing = {t["id"]: t for t in study["theories"]}
        additions = []
        for name in names:
            path, exam, bank = available[name]
            if len(bank["exams"]) != 1 or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
                raise ValueError("each screened bank must contain one theory with a safe directory name")
            prior = existing.get(exam.theory.id)
            if prior:
                if prior["bank_id"] != bank["bank_id"]:
                    raise ValueError(f"Exam bank changed for registered theory {name}")
                continue
            if any(t["name"] == name for t in study["theories"]):
                raise ValueError(f"Theory name already registered with different axioms: {name}")
            for model in study["models"]:
                run_explore_evaluation(root / model["config"], input_path=path, dry_run=True)
            additions.append((name, path, exam, bank))
        for name, path, exam, bank in additions:
            relative = f"theories/{name}/bank.json"
            destination = root / relative
            if destination.exists() and _read(destination)["bank_id"] != bank["bank_id"]:
                raise ValueError(f"Conflicting frozen bank: {destination}")
            write_json(destination, bank)
            study["theories"].append({"name": name, "id": exam.theory.id, "bank_id": bank["bank_id"],
                "bank": relative, "questions": len(exam.questions), "source": str(path.resolve())})
        write_json(root / "study.json", study)
    return len(additions)


def _jobs(root, study):
    for model in study["models"]:
        if digest(yaml.safe_load((root / model["config"]).read_text())) != model["config_hash"]:
            raise ValueError(f"Study configuration changed: {model['config']}")
    for theory in study["theories"]:
        for model in study["models"]:
            run = root / "theories" / theory["name"] / model["slug"]
            yield theory, model, run


def summarize(root, active=(), attempted=()):
    study, rows, scores = _read(root / "study.json"), [], []
    for theory, model, run in _jobs(root, study):
        saved = _read(run / "run.json") if (run / "run.json").exists() else {}
        checkpoint = (run / "checkpoint.json").exists()
        state = saved.get("status", "preparing" if run in active else "queued")
        if run not in active and (checkpoint or run in attempted) and state != "completed":
            state = "needs_resume"
        rows.append({"theory": theory["name"], "model": model["model"], "status": state,
                     "answers_saved": len(saved.get("predictions", [])), "run": str(run.relative_to(root))})
        for condition in ("baseline", "guided"):
            predictions = [p for p in saved.get("predictions", []) if p["condition"] == condition]
            scored = [p for p in predictions if p["correct"] is not None]
            correct = sum(p["correct"] is True for p in scored)
            scores.append({"theory": theory["name"], "model": model["model"], "condition": condition,
                           "run_status": state, "scored": len(scored), "correct": correct,
                           "accuracy": correct / len(scored) if scored else ""})
    write_json(root / "summary.json", {"theories": len(study["theories"]), "runs": rows})
    temporary = root / "summary.csv.tmp"
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("theory", "model", "condition", "run_status",
                                                    "scored", "correct", "accuracy"))
        writer.writeheader()
        writer.writerows(scores)
    temporary.replace(root / "summary.csv")
    return rows


def advance(root, *, watch=False, resume=False, retry_transport_errors=False):
    """Prepare one theory per model at a time, allowing remote batches to overlap."""
    root = Path(root).resolve()
    if retry_transport_errors and (not resume or _read(root / "study.json")["answer_mode"] != "standard"):
        raise ValueError("--retry-transport-errors requires --resume and a standard study")
    active, attempted = {}, set()
    with _lock(root / ".runner.lock"):
        (root / "logs").mkdir(exist_ok=True)
        try:
            while True:
                for run, (process, model) in list(active.items()):
                    code = process.poll()
                    if code is not None:
                        print(f"Finished {run.parent.name}/{model}: exit {code}", flush=True)
                        del active[run]
                study = _read(root / "study.json")
                busy = set()
                for run, (_, model) in active.items():
                    saved = _read(run / "run.json") if (run / "run.json").exists() else {}
                    # Guides are finished before this state. Keep the child polling,
                    # but let the next theory prepare while its remote batches run.
                    if study["answer_mode"] == "batch" and saved.get("status") == "waiting_for_batches":
                        continue
                    busy.add(model)
                for theory, model, run in _jobs(root, study):
                    if model["model"] in busy or run in attempted:
                        continue
                    saved = _read(run / "run.json") if (run / "run.json").exists() else {}
                    if saved.get("status") == "completed" and (run / "report.md").is_file():
                        continue
                    checkpoint = (run / "checkpoint.json").exists()
                    if run.exists() and (not checkpoint or not resume):
                        continue
                    args = [sys.executable, "-u", "-m", "equational", "explore-eval",
                            "--input", str(root / theory["bank"]), "--config", str(root / model["config"]),
                            "--output", str(run)]
                    if checkpoint:
                        args.append("--resume")
                        if retry_transport_errors:
                            args.append("--retry-transport-errors")
                    if study["answer_mode"] == "batch":
                        args.append("--watch")
                    logfile = root / "logs" / f"{theory['name']}--{model['slug']}.log"
                    with logfile.open("a") as log:
                        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log,
                                                   stderr=subprocess.STDOUT, start_new_session=True)
                    active[run] = process, model["model"]
                    attempted.add(run)
                    busy.add(model["model"])
                    print(f"Started {theory['name']}/{model['model']}: PID {process.pid}", flush=True)
                rows = summarize(root, active, attempted)
                if not active and not watch:
                    return 0 if all(r["status"] == "completed" for r in rows) else 1
                sleep(5)
        finally:
            for process, _ in active.values():
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            for process, _ in active.values():
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            summarize(root, attempted=attempted)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--study", required=True)
    init.add_argument("--config", required=True)
    add = sub.add_parser("add")
    add.add_argument("--study", required=True)
    add.add_argument("--screen", required=True)
    add.add_argument("--theories", nargs="+", required=True)
    run = sub.add_parser("run")
    run.add_argument("--study", required=True)
    run.add_argument("--watch", action="store_true", help="Wait for additional registered theories")
    run.add_argument("--resume", action="store_true", help="Also resume existing unfinished runs once")
    run.add_argument("--retry-transport-errors", action="store_true",
                     help="with --resume, retry lost standard responses; prior billing may be unknown")
    args = parser.parse_args(argv)
    if args.command == "init":
        initialize(args.study, args.config)
    elif args.command == "add":
        print(f"Added {add_theories(args.study, args.screen, args.theories)} theories")
    else:
        def interrupted(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupted)
        return advance(args.study, watch=args.watch, resume=args.resume,
                       retry_transport_errors=args.retry_transport_errors)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
