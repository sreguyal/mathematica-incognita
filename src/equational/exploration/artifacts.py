"""Exploration — artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path


def text_hash(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _json(record):
    return json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":"))


@dataclass(frozen=True)
class ExplorationArtifact:
    """Original notes and the experiment that produced them.

    ``objective`` is the selected exploration template name. ``usage`` retains
    one entry per attempt, with None for attempts lacking reported usage.
    A parent ID can describe a later-round artifact; it does not schedule a
    continuation or imply that the parent's mathematics is certified.
    """

    notes: str
    theory: str
    objective: str
    prompt: str
    model: str
    settings: dict
    origin: dict
    status: str
    finish_reason: str | None
    usage: tuple[dict | None, ...]
    parent_artifact_id: str | None = None

    def __post_init__(self):
        for name in ("theory", "objective", "prompt", "model"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"artifact {name} must be nonempty text")
        if not isinstance(self.notes, str):
            raise ValueError("artifact notes must be text, even for an empty completion")
        if self.status not in ("succeeded", "failed", "truncated", "skipped"):
            raise ValueError("invalid artifact completion status")
        if self.finish_reason is not None and not isinstance(self.finish_reason, str):
            raise ValueError("invalid artifact finish reason")
        if not isinstance(self.settings, dict) or not isinstance(self.origin, dict):
            raise ValueError("artifact settings and origin must be mappings")
        if not isinstance(self.usage, tuple) or any(u is not None and not isinstance(u, dict) for u in self.usage):
            raise ValueError("artifact usage must contain a mapping or None per attempt")
        if self.parent_artifact_id is not None:
            _validate_hash(self.parent_artifact_id)
        # Snapshot caller-owned mappings; the on-disk envelope also checks all
        # metadata as part of the artifact identity.
        for name in ("settings", "origin"):
            object.__setattr__(self, name, json.loads(_json(getattr(self, name))))
        object.__setattr__(self, "usage", tuple(json.loads(_json(self.usage))))

    @property
    def notes_sha256(self):
        return text_hash(self.notes)

    @property
    def theory_fingerprint(self):
        return text_hash(self.theory)

    @property
    def prompt_sha256(self):
        return text_hash(self.prompt)

    @property
    def artifact_id(self):
        return text_hash(_json({"format_version": 1, **asdict(self)}))

    @property
    def reusable(self):
        """Require an explicit normal finish, not just nonempty partial text."""
        return self.status == "succeeded" and self.finish_reason == "stop" and bool(self.notes.strip())

    def validate_for(self, theory: str):
        if not self.reusable:
            raise ValueError("exploration artifact did not finish normally with nonempty notes")
        if self.theory != theory:
            raise ValueError("exploration artifact belongs to a different theory presentation")

    def record(self):
        # The content-addressed artifact ID already covers every field.  Older
        # records also stored separate notes, theory, and prompt hashes; readers
        # still accept those fields, but new records do not duplicate them.
        return {"format_version": 1, **asdict(self), "artifact_id": self.artifact_id}


def _validate_hash(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("artifact reference must be a SHA-256 identifier")


def read_exploration_artifact(path: str | Path) -> ExplorationArtifact:
    """Read a standalone record and check its ID before it can be reused."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(record, dict) or type(record.get("format_version")) is not int or record["format_version"] != 1:
            raise ValueError("unsupported exploration artifact format")
        fields = dict(record)
        fields.pop("format_version")
        artifact_id = fields.pop("artifact_id")
        # Transitional compatibility for artifacts written before the redundant
        # component hashes were deprecated.
        legacy_hashes = {name: fields.pop(name) for name in (
            "notes_sha256", "theory_fingerprint", "prompt_sha256") if name in fields}
        if not isinstance(fields.get("usage"), list):
            raise ValueError("artifact usage must be an array")
        fields["usage"] = tuple(fields["usage"])
        artifact = ExplorationArtifact(**fields)
        if artifact_id != artifact.artifact_id or any(
                value != getattr(artifact, name) for name, value in legacy_hashes.items()):
            raise ValueError("exploration artifact hash mismatch")
        return artifact
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("malformed exploration artifact") from exc


def write_exploration_artifact(path: str | Path, artifact: ExplorationArtifact) -> Path:
    """Create a new snapshot; never overwrite an existing artifact."""
    if not isinstance(artifact, ExplorationArtifact):
        raise ValueError("expected an ExplorationArtifact")
    path = Path(path)
    content = json.dumps(artifact.record(), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)
    return path
