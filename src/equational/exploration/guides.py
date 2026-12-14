"""Exploration — guides."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

from equational.exploration.artifacts import ExplorationArtifact, read_exploration_artifact
from equational.persistence import digest


@dataclass(frozen=True)
class Guide:
    author: str
    theory_id: str
    repetition: int
    notes: str
    kind: str = "exploration"
    status: str = "succeeded"
    artifact: ExplorationArtifact | None = None
    source: dict = field(default_factory=dict)
    condition: str = "free"

    @property
    def reusable(self):
        return (self.status in ("succeeded", "imported") and bool(self.notes.strip())
                and (self.artifact is None or self.artifact.reusable))

    @property
    def id(self):
        return digest(self.record())

    def record(self):
        return {"author": self.author, "theory_id": self.theory_id, "repetition": self.repetition,
                "notes": self.notes, "kind": self.kind, "status": self.status,
                "condition": self.condition, "source": self.source,
                "artifact_id": self.artifact.artifact_id if self.artifact else None}


def imported_guide(theory, *, author, path, repetition=0):
    path = Path(path).resolve()
    content = path.read_text(encoding="utf-8")
    artifact = read_exploration_artifact(path) if path.suffix == ".json" else None
    if artifact is not None:
        artifact.validate_for(theory.text)
        content = artifact.notes
        if artifact.model != author:
            raise ValueError("imported guide author disagrees with artifact explorer")
    if not content.strip():
        raise ValueError("imported guide is empty")
    return Guide(author, theory.id, repetition, content, "existing", "imported", artifact,
                 {"path": str(path), "file_sha256": sha256(path.read_bytes()).hexdigest(),
                  "completion_provenance_known": artifact is not None,
                  "theory_association": "artifact-validated" if artifact else "explicitly declared by configuration"}, condition="existing")
