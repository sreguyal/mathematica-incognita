"""Collect independent checker explorations, then compute objective reports."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

from equational.certification.certifier import CertificationSettings
from equational.experiments_diversity.analysis import analyze_explorations
from equational.experiments_diversity.config import CheckerProtocol
from equational.exploration.session import explore
from equational.exploration.settings import ExplorationSettings
from equational.inference.openrouter import OpenRouterClient
from equational.inference.execution import execute_request
from equational.inference.policy import ModelPolicy
from equational.inference.usage import usage_record
from equational.persistence import write_json
from equational.theories.records import theory_record


class _ServiceTierClient:
    """Apply the experiment's per-model tier to every conversation turn."""

    def __init__(self, client, service_tiers):
        self.client, self.service_tiers = client, service_tiers

    def execute_job(self, job, config, settings, root):
        config = replace(config, service_tier=self.service_tiers.get(job.model, config.service_tier))
        # The shared resume path retries explicit transient server failures
        # (including Flex capacity errors), with each attempt in the audit.
        # It reuses existing generated responses and never changes the tier.
        return execute_request(job, self.client, config, settings, root, resume=True)


def run_checker_experiment(theories, *, explorers, output, protocol=CheckerProtocol(),
                           certification=CertificationSettings(), client=None, progress=None,
                           service_tiers=None):
    """Save checker behavior even when an exploration fails to finish its notes.

    No exam generation or judge call is part of this experiment. Each call to
    ``explore`` creates a fresh checker session and a fresh conversation.
    """
    theories = tuple(theories)
    if not theories or len({t.id for t in theories}) != len(theories):
        raise ValueError("theories must be nonempty and distinct")
    if not explorers or any(not isinstance(model, str) or not model.strip() or not isinstance(policy, ModelPolicy)
                            for model, policy in explorers.items()):
        raise ValueError("explorers must map model IDs to ModelPolicy values")
    if not isinstance(protocol, CheckerProtocol) or not isinstance(certification, CertificationSettings):
        raise ValueError("expected CheckerProtocol and CertificationSettings")
    service_tiers = {} if service_tiers is None else dict(service_tiers)
    if any(model not in explorers or tier not in {"default", "flex", "priority", "fast"}
           for model, tier in service_tiers.items()):
        raise ValueError("service_tiers must map explorer models to default, flex, priority, or fast")
    root = Path(output)
    if root.exists():
        raise ValueError("experiment output directory must be new")
    client = client or OpenRouterClient.from_env(timeout_seconds=1800)
    if service_tiers:
        client = _ServiceTierClient(client, service_tiers)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "plan.json", {
        "experiment": "checker_diversity", "theories": [theory_record(t) for t in theories],
        "explorers": {model: asdict(policy) for model, policy in explorers.items()},
        "protocol": asdict(protocol), "certification": asdict(certification),
        "service_tiers": service_tiers,
        "exploration_prompt_condition": "checker_available",
    })
    # Interleave theories so concurrent batches do not systematically put one
    # theory earlier. Keep labels in planned order, independent of completion.
    jobs = [(theory, model, policy, repetition)
            for repetition in range(protocol.repetitions)
            for theory in theories for model, policy in explorers.items()]
    completed, runs, calls = {}, [], []

    def save(status, error=None):
        write_json(root / "run.json", {"status": status, "error": error, "runs": runs,
                                      "runs_planned": len(jobs), "usage": usage_record(calls)})

    def collect(job):
        theory, model, policy, repetition = job
        return explore(
            theory, model, policy,
            ExplorationSettings(checker_quota=protocol.checker_quota, max_attempts=protocol.max_attempts),
            client, repetition=repetition, root=root, certification=certification,
        )

    save("running")
    try:
        if progress:
            progress(f"Starting {len(jobs)} explorations with concurrency {protocol.concurrency}; "
                     f"up to {protocol.checker_quota} checks each")
        with ThreadPoolExecutor(max_workers=protocol.concurrency) as pool:
            futures = {pool.submit(collect, job): index for index, job in enumerate(jobs)}
            for future in as_completed(futures):
                index = futures[future]
                theory, model, _, repetition = jobs[index]
                guide, outcomes = future.result()
                calls.extend(outcomes)
                path = root / "artifacts" / f"{guide.artifact.artifact_id}.json"
                completed[index] = {"artifact": str(path.relative_to(root)), "theory_id": theory.id,
                                    "model": model, "repetition": repetition, "status": guide.artifact.status,
                                    "checks_used": guide.artifact.origin["checks_used"]}
                runs[:] = [completed[i] for i in sorted(completed)]
                save("running")
                if progress:
                    progress(f"Saved {len(runs)}/{len(jobs)}: {theory.name}, {model}, "
                             f"repetition {repetition + 1}: {guide.artifact.status}, "
                             f"{completed[index]['checks_used']} checks")
        report = analyze_explorations([root / row["artifact"] for row in runs], output=root / "analysis")
        save("completed" if all(r["status"] == "succeeded" for r in runs) else "completed_with_failures")
        if progress:
            progress(f"Checker report: {root / 'analysis' / 'report.md'}")
        return report
    except Exception as exc:
        save("failed", f"{type(exc).__name__}: {exc}")
        raise
