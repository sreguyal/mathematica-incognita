"""Commands."""

from __future__ import annotations

import yaml
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from equational.certification.certifier import OFFLINE_CERTIFICATION
from equational.experiments_utility.config import Protocol
from equational.experiments_utility.design import experiment_plan
from equational.experiments_utility.structural import run_experiment
from equational.exploration.guides import imported_guide
from equational.inference.policy import ModelPolicy
from equational.persistence import digest, write_json
from equational.questions.exam_serialization import read_exam_bank, write_exam_bank
from equational.theories.artifacts import load_theories


_BUNDLED_CONFIGS = Path(__file__).resolve().parent / "configs" / "phases"


def default_config(filename):
    bundled = _BUNDLED_CONFIGS / filename
    if bundled.is_file():
        return bundled
    return Path(__file__).resolve().parents[2] / "configs" / "phases" / filename


def _load(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("configuration must be a mapping")
    return config


def _output(config, path, explicit, phase):
    if explicit is not None:
        return Path(explicit)
    configured = config.get("output_root", "../../output")
    relative_to = Path(path).resolve().parent
    if relative_to == _BUNDLED_CONFIGS:
        # Use the same relative layout as a checkout beneath the working directory.
        relative_to = Path.cwd() / "configs" / "phases"
    root = (relative_to / configured).resolve()
    return root / phase / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _progress(text):
    print(text, flush=True)


def run_exam_writing(config_path, *, input_path, output_directory=None):
    config = _load(config_path)
    if set(config)-{"questions", "certification", "output_root"}:
        raise ValueError("unknown structural-exams configuration fields")
    output = _output(config, config_path, output_directory, "structural-exams")
    if output.exists():
        raise ValueError("output directory must be new")
    source_path = Path(input_path)
    if source_path.is_dir():
        matches = [source_path/n for n in ("theories.json", "structures.json", "bank.json") if (source_path/n).is_file()]
        if len(matches) != 1:
            raise ValueError("select an explicit theory input file")
        source_path = matches[0]
    theories = load_theories(source_path)
    from equational.questions.exam_generation import ExamSettings, build_exam_bank
    settings = ExamSettings(**config.get("questions", {}))
    certification = replace(OFFLINE_CERTIFICATION, **config.get("certification", {}))
    source = {"path": str(source_path.resolve()), "config": config,
              "input_sha256": sha256(source_path.read_bytes()).hexdigest()}
    checkpoints = output.with_name(output.name + "-checkpoints")
    checkpoints.mkdir(parents=True, exist_ok=False)
    def save_theory(exam, diagnostic):
        path = write_exam_bank(
            checkpoints / diagnostic["theory"]["id"], (exam,) if exam else (),
            settings=settings, certification=certification, diagnostics=(diagnostic,), source=source)
        _progress(f"Saved {diagnostic['theory']['name']}: {path}")
    exams, diagnostics = build_exam_bank(
        theories, settings=settings, certification=certification, progress=_progress,
        on_theory_complete=save_theory,
    )
    result = write_exam_bank(output, exams, settings=settings, certification=certification, diagnostics=diagnostics,
                             source=source)
    write_json(checkpoints / "complete.json", {"bank": str(result.resolve()),
                                              "theories": len(theories), "admitted": len(exams)})
    _progress(f"Admitted {len(exams)}/{len(theories)} theories; see summary.md for family shortfalls.")
    return result


def run_explore_evaluation(config_path, *, input_path, output_directory=None, exam_numbers=None,
                          dry_run=False, repetitions=None, resume=False, watch=False, attach_batches=(),
                          retry_transport_errors=False, retry_batch_standard=False):
    config = _load(config_path)
    allowed = {"explorers", "receivers", "protocol", "guides", "output_root", "answer_mode", "batch_providers", "service_tiers"}
    if set(config)-allowed:
        raise ValueError(f"unknown structural evaluation settings: {sorted(set(config)-allowed)}")
    answer_mode = config.get("answer_mode", "standard")
    if answer_mode not in ("standard", "batch"):
        raise ValueError("answer_mode must be standard or batch")
    if resume and (output_directory is None or dry_run):
        raise ValueError("--resume requires --output and cannot be combined with --dry-run")
    if retry_transport_errors and (not resume or answer_mode != "standard"):
        raise ValueError("--retry-transport-errors requires --resume and answer_mode: standard")
    batch_providers = config.get("batch_providers", {})
    service_tiers = config.get("service_tiers", {})
    if (not isinstance(service_tiers, dict)
            or any(m not in (set(config.get("explorers", {})) | set(config.get("receivers", {})))
                   or tier not in ("default", "flex", "priority", "fast")
                   for m, tier in service_tiers.items())):
        raise ValueError("service_tiers must map configured models to default, flex, priority, or fast")
    if (not isinstance(batch_providers, dict)
            or any(m not in config.get("receivers", {}) or not isinstance(p, str) or not p.strip()
                   for m, p in batch_providers.items())):
        raise ValueError("batch_providers must map receiver models to provider slugs")
    exams, bank = read_exam_bank(input_path)
    if exam_numbers is not None:
        if (not exam_numbers or len(set(exam_numbers)) != len(exam_numbers)
                or any(type(n) is not int or not 1 <= n <= len(exams) for n in exam_numbers)):
            raise ValueError("exam numbers must be distinct valid one-based indices")
        exams = tuple(exams[n-1] for n in exam_numbers)
    explorers = {m: ModelPolicy(**{"max_tokens": 30000, **p}) for m, p in config.get("explorers", {}).items()}
    receivers = {m: ModelPolicy(**p) for m, p in config.get("receivers", {}).items()}
    if repetitions is not None:
        config["protocol"] = {**config.get("protocol", {}), "repetitions": repetitions}
    protocol = Protocol(**config.get("protocol", {}))
    by_name = {key: e.theory for e in exams for key in (e.theory.name, e.theory.id)}
    guides = []
    for entry in config.get("guides", []):
        if entry["theory"] not in by_name:
            raise ValueError("supplied guide refers to an unselected theory")
        guides.append(imported_guide(by_name[entry["theory"]], author=entry["author"],
                                     path=Path(config_path).resolve().parent / entry["path"],
                                     repetition=entry.get("repetition", 0)))
    plan = experiment_plan(exams, explorers, receivers, protocol, guides)
    plan.update(bank_id=bank["bank_id"], config_sha256=digest(config), answer_mode=answer_mode,
                batch_providers=batch_providers)
    if service_tiers:
        plan["service_tiers"] = service_tiers
    if dry_run:
        import json
        if output_directory is not None:
            root = Path(output_directory)
            root.mkdir(parents=True, exist_ok=False)
            write_json(root / "plan.json", plan)
        return json.dumps(plan, indent=2)
    output = _output(config, config_path, output_directory, "structural-eval")
    if output.exists() and not resume:
        raise ValueError("output directory must be new")
    report = run_experiment(exams, explorers=explorers, receivers=receivers, protocol=protocol, guides=guides,
                   output=output, bank_id=bank["bank_id"], progress=_progress, configuration=config,
                   answer_mode=answer_mode, batch_providers=batch_providers, service_tiers=service_tiers,
                   resume=resume, watch=watch, attach_batches=attach_batches,
                   retry_transport_errors=retry_transport_errors, retry_batch_standard=retry_batch_standard)
    return output / ("report.md" if report is not None else "run.json")
