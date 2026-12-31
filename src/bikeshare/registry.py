from __future__ import annotations

import fcntl
import json
import re
from dataclasses import dataclass
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from bikeshare.data import atomic_write, sha256

ARTIFACT_SCHEMA = 1
MODEL_VERSION = re.compile(r"[a-f0-9]{24}")
ARTIFACT_LIBRARIES = ("scikit-learn", "numpy", "scipy", "joblib")


def canonical_json(obj: object) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


@dataclass(frozen=True)
class Bundle:
    version: str
    model: object
    evidence: dict


class Registry:
    """Immutable model bundles with an atomic, writer-locked champion pointer."""

    def __init__(self, root: Path):
        self.root = root

    def publish(self, model: object, evidence: dict) -> Bundle:
        models = self.root / "models"
        models.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=models) as stage_name:
            stage = Path(stage_name)
            artifact = stage / "model.joblib"
            joblib.dump(model, artifact, compress=3)
            metadata = canonical_json(
                {
                    "artifact_schema": ARTIFACT_SCHEMA,
                    "libraries": {library: version(library) for library in ARTIFACT_LIBRARIES},
                    **evidence,
                    "model_sha256": sha256(artifact.read_bytes()),
                }
            )
            bundle_id = sha256(metadata)[:24]
            (stage / "manifest.json").write_bytes(metadata)
            stage.chmod(0o755)
            try:
                stage.rename(models / bundle_id)
            except OSError:
                # Concurrent identical publication may already own the destination.
                if not (models / bundle_id).is_dir():
                    raise
            return self.load(bundle_id)

    def load(self, bundle_id: str) -> Bundle:
        if not MODEL_VERSION.fullmatch(bundle_id):
            raise ValueError("invalid model version")
        directory = self.root / "models" / bundle_id
        metadata = (directory / "manifest.json").read_bytes()
        if sha256(metadata)[:24] != bundle_id:
            raise ValueError("manifest digest does not match model version")
        evidence = json.loads(metadata)
        if evidence["artifact_schema"] != ARTIFACT_SCHEMA:
            raise ValueError("unsupported model artifact schema")
        for library in ARTIFACT_LIBRARIES:
            if evidence["libraries"][library] != version(library):
                raise ValueError(f"incompatible model artifact dependency: {library}")
        artifact = (directory / "model.joblib").read_bytes()
        if sha256(artifact) != evidence["model_sha256"]:
            raise ValueError("model artifact digest mismatch")
        # joblib executes pickle loaders. Only load bundles from the trusted registry.
        return Bundle(bundle_id, joblib.load(BytesIO(artifact)), evidence)

    def active_version(self) -> str:
        pointer = self._pointer()
        if pointer is None:
            raise FileNotFoundError("no active champion")
        return pointer["active"]

    def _pointer(self) -> dict | None:
        try:
            return json.loads((self.root / "current.json").read_bytes())
        except FileNotFoundError:
            return None

    def promote(self, bundle_id: str) -> str:
        with (self.root / ".writer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = self._pointer()
            active = current["active"] if current is not None else None
            if bundle_id == active:
                return bundle_id
            bundle = self.load(bundle_id)
            if bundle.evidence.get("approved") is not True:
                raise ValueError("model did not pass the quality gate")
            if active is None and bundle.evidence.get("kind") != "bootstrap":
                raise ValueError("initialize the registry with an approved bootstrap model")
            if active is not None and bundle.evidence.get("champion") != active:
                raise ValueError("champion changed since validation")
            self._switch(bundle_id, active)
            return bundle_id

    def rollback(self) -> str:
        with (self.root / ".writer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = self._pointer()
            if current is None or current["previous"] is None:
                raise ValueError("no previous champion is available")
            prior = self.load(current["previous"])
            self._switch(prior.version, current["active"])
            return prior.version

    def _switch(self, active: str, previous: str | None) -> None:
        atomic_write(
            self.root / "current.json",
            canonical_json(
                {
                    "active": active,
                    "previous": previous,
                }
            ),
        )
