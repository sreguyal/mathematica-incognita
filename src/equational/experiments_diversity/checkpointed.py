"""Resumable checker explorations with standard calls or successive batch turns."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, fields
import json
from pathlib import Path
from time import perf_counter, sleep

from equational.certification.artifacts import entailment_from_record
from equational.certification.certifier import CertificationSettings
from equational.certification.context import entailment_key
from equational.certification.evidence import EntailmentCheck
from equational.experiments_diversity.config import CheckerProtocol
from equational.experiments_diversity.pooled import summarize_usage
from equational.exploration.artifacts import read_exploration_artifact
from equational.exploration.checker import CheckerSession
from equational.exploration.prompts import exploration_prompt
from equational.exploration.session import explore
from equational.exploration.settings import ExplorationSettings
from equational.inference.batch import BatchPending, PipelineClient
from equational.inference.execution import response_directory
from equational.inference.openrouter import OpenRouterClient
from equational.persistence import digest, write_json
from equational.theories.records import theory_record


class PersistentChecker(CheckerSession):
    """Replay exact saved verdicts and restore the original within-run cache."""

    def __init__(self, theory, quota, settings, directory):
        super().__init__(theory, quota, settings)
        self.directory = Path(directory)
        self.index = 0

    def call(self, name, arguments):
        self.index += 1
        path = self.directory / f"check-{self.index:03d}.json"
        identity = dict(theory=self.theory.id, quota=self.quota, certification=asdict(self.checker.settings),
                        name=name, arguments=arguments)
        if path.exists():
            record = json.loads(path.read_text())
            if digest(record["identity"]) != digest(identity):
                raise ValueError(f"Saved checker request differs: {path}")
            result = record["result"]
            if name == "check_entailment" and result["status"] in {"proved", "refuted", "unresolved"}:
                check = entailment_from_record({f.name: result[f.name] for f in fields(EntailmentCheck)})
                context = self.checker.context
                if check.status == "unresolved":
                    context.unknowns[entailment_key(check.premises, check.conclusion), self.checker.solver_settings] = check
                else:
                    before = len(context.evidence)
                    context.remember(check)
                    if self.checker.settings.lemma_limit and check.status == "proved" and len(context.evidence) > before:
                        context.unknowns.clear()
            self.used = min(self.used + 1, self.quota)
            if result["quota_remaining"] != self.remaining:
                raise ValueError(f"Saved checker quota differs: {path}")
            self.last_result = result
            self.last_elapsed_seconds = record["elapsed_seconds"]
            return record["response"]
        started = perf_counter()
        response = super().call(name, arguments)
        self.last_elapsed_seconds = perf_counter() - started
        write_json(path, dict(identity=identity, response=response, result=self.last_result,
                             elapsed_seconds=self.last_elapsed_seconds))
        return response


def run_checkpointed(theories, *, model, policy, output, protocol=CheckerProtocol(),
                     certification=CertificationSettings(), mode="standard", provider=None,
                     service_tier=None, watch=True, poll_seconds=60, client=None, progress=print, attach_batches=None):
    """Advance one model independently; preserve all responses and checker feedback.

    Completed/partial exploration artifacts are final observations, as in the
    original diversity study. Infrastructure interruptions stay resumable.
    Batch requests for the same turn share a provider batch across explorations.
    """
    try:
        import fcntl
    except ImportError:
        raise ValueError("Checkpointed checker runs require POSIX file locking") from None
    theories = tuple(theories)
    if mode not in {"standard", "batch"} or not theories or len({t.id for t in theories}) != len(theories):
        raise ValueError("Expected distinct theories and standard or batch mode")
    if poll_seconds <= 0 or not isinstance(protocol, CheckerProtocol):
        raise ValueError("Expected a positive polling interval and CheckerProtocol")
    if mode == "batch" and not provider:
        raise ValueError("Batch mode requires an explicit provider")
    if service_tier not in {None, "default", "flex", "priority", "fast"}:
        raise ValueError("Invalid service tier")
    if mode == "batch" and service_tier is not None:
        raise ValueError("Service tier selection requires standard request mode")
    service_tiers = {model: service_tier} if service_tier is not None else {}
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    settings = ExplorationSettings(checker_quota=protocol.checker_quota, max_attempts=protocol.max_attempts)
    plan = dict(experiment="checker_diversity", theories=[theory_record(t) for t in theories],
                explorers={model: asdict(policy)}, protocol=asdict(protocol), certification=asdict(certification),
                mode=mode, batch_provider=provider, service_tiers=service_tiers,
                exploration_prompt_condition="checker_available",
                prompt_hashes={t.id: digest(exploration_prompt(t, settings, certification)) for t in theories})
    with (root / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another worker owns {root}") from None
        plan_path = root / "plan.json"
        if plan_path.exists():
            if digest(json.loads(plan_path.read_text())) != digest(plan):
                raise ValueError("Saved diversity plan differs; refusing to change a running experiment")
        else:
            if any((root / "responses").glob("*")) or any((root / "batches").glob("*")):
                raise ValueError("Existing requests have no matching plan")
            write_json(plan_path, plan)
        standard = client or OpenRouterClient.from_env(timeout_seconds=1800 if mode == "standard" else 60)
        pipeline = PipelineClient(standard, root, batch_exploration=mode == "batch",
                                  providers={model: provider} if provider else {}, service_tiers=service_tiers)
        for local, remote in (attach_batches or {}).items():
            pipeline.attach(local, remote)
        jobs = [(theory, repetition) for repetition in range(protocol.repetitions) for theory in theories]
        positions = {(t.id, rep): i for i, (t, rep) in enumerate(jobs)}
        completed, usage = {}, {}
        for path in sorted((root / "artifacts").glob("*.json")):
            artifact = read_exploration_artifact(path)
            key = artifact.origin["theory_id"], artifact.origin["repetition"]
            if key not in positions or artifact.model != model:
                raise ValueError(f"Unexpected exploration artifact: {path}")
            index = positions[key]
            theory, _ = jobs[index]
            if (artifact.theory != theory.text or digest(artifact.prompt) != plan["prompt_hashes"][theory.id]
                    or artifact.settings != {"policy": asdict(policy), "settings": asdict(settings),
                                             "certification": asdict(certification)}):
                raise ValueError(f"Artifact settings differ from frozen plan: {path}")
            if index in completed:
                raise ValueError(f"Multiple final artifacts for the same exploration: {path}")
            completed[index] = dict(artifact=str(path.relative_to(root)), theory_id=key[0], model=model,
                                    repetition=key[1], status=artifact.status, checks_used=artifact.origin["checks_used"])
            usage[index] = artifact.usage

        def save(status, error=None):
            write_json(root / "run.json", dict(status=status, error=error,
                runs=[completed[i] for i in sorted(completed)], runs_planned=len(jobs),
                usage=summarize_usage([u for i in sorted(usage) for u in usage[i]]), batches=pipeline.summary()))

        def collect(index):
            theory, repetition = jobs[index]
            session = f"{theory.id}-exploration-{repetition}"
            checker = PersistentChecker(theory, protocol.checker_quota, certification,
                                        root / response_directory(model, session) / "checker-checkpoints")
            return explore(theory, model, policy, settings, pipeline, repetition=repetition,
                           root=root, certification=certification, checker=checker)

        try:
            while len(completed) < len(jobs):
                pipeline.refresh()
                save("running")
                errors = []
                with ThreadPoolExecutor(max_workers=protocol.concurrency) as pool:
                    futures = {pool.submit(collect, i): i for i in range(len(jobs)) if i not in completed}
                    for future in as_completed(futures):
                        index = futures[future]
                        try:
                            guide, _ = future.result()
                        except BatchPending:
                            continue
                        except Exception as exc:
                            errors.append(f"{jobs[index][0].name}/repeat-{jobs[index][1]}: {type(exc).__name__}: {exc}")
                            continue
                        artifact = guide.artifact
                        completed[index] = dict(artifact=f"artifacts/{artifact.artifact_id}.json",
                            theory_id=guide.theory_id, model=model, repetition=guide.repetition,
                            status=artifact.status, checks_used=artifact.origin["checks_used"])
                        usage[index] = artifact.usage
                        save("running")
                        progress(f"{model}: saved {len(completed)}/{len(jobs)} explorations; "
                                 f"{jobs[index][0].name} repeat {guide.repetition+1}: {artifact.status}")
                # Reconciliation errors cannot cause new paid submissions on this pass.
                if errors:
                    raise ValueError("\n".join(errors))
                queued = len(pipeline.queued)
                before = {b.get("remote", {}).get("id") for b in pipeline.manifests if b.get("state") == "submitted"}
                pipeline.submit()
                if len(completed) == len(jobs):
                    break
                save("waiting_for_batches")
                accepted = [b for b in pipeline.manifests if b.get("state") == "submitted"
                            and b.get("remote", {}).get("id") not in before]
                progress(f"{model}: {len(completed)}/{len(jobs)} explorations finished; "
                         f"{queued} ready next-turn requests; {len(accepted)} new batches accepted "
                         f"({sum(len(b['requests']) for b in accepted)} requests); waiting for batch results")
                if not watch:
                    return json.loads((root / "run.json").read_text())
                sleep(poll_seconds)
            status = "completed" if all(r["status"] == "succeeded" for r in completed.values()) else "completed_with_failures"
            save(status)
            return json.loads((root / "run.json").read_text())
        except BaseException as exc:
            save("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", f"{type(exc).__name__}: {exc}")
            raise
