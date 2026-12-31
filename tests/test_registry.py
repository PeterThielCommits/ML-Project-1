from pathlib import Path

import pytest

from bikeshare.registry import Registry


def test_rejected_or_stale_bundles_cannot_be_promoted(tmp_path):
    registry = Registry(tmp_path)
    first = registry.publish(None, {"approved": True, "kind": "bootstrap"})
    registry.promote(first.version)
    second = registry.publish(None, {"approved": True, "champion": first.version})
    registry.promote(second.version)
    stale = registry.publish(None, {"approved": True, "champion": first.version, "trial": 2})
    rejected = registry.publish(None, {"approved": False, "champion": second.version})
    with pytest.raises(ValueError, match="changed"):
        registry.promote(stale.version)
    with pytest.raises(ValueError, match="quality gate"):
        registry.promote(rejected.version)
    assert registry.active_version() == second.version
    assert registry.rollback() == first.version


def test_registry_rejects_corrupt_artifact_and_path_traversal(tmp_path):
    registry = Registry(tmp_path)
    bundle = registry.publish(None, {"approved": True, "kind": "bootstrap"})
    artifact = Path(tmp_path, "models", bundle.version, "model.joblib")
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        registry.load(bundle.version)
    with pytest.raises(ValueError, match="invalid model version"):
        registry.load("../escape")
