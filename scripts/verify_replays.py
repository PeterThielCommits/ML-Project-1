"""Exercise historical stress paths without modifying the working champion."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from bikeshare.cli import revision
from bikeshare.data import atomic_write
from bikeshare.registry import Registry, canonical_json
from bikeshare.replay import run_replay

EXPECTED = {
    "stable": "healthy",
    "covariate": "data_drift",
    "label_delay": "insufficient_evidence",
    "demand_shock": "retrain_recommended",
}


def main() -> None:
    state = Path("var")
    source = state / "data" / "hour.csv"
    original = Registry(state / "registry")
    champion = original.active_version()
    with TemporaryDirectory(dir=state) as directory:
        isolated = Registry(Path(directory) / "registry")
        shutil.copytree(
            original.root / "models" / champion,
            isolated.root / "models" / champion,
        )
        isolated.promote(champion)
        reports = {
            scenario: run_replay(
                source,
                state / "verification" / scenario,
                isolated,
                scenario,
                revision(),
            )
            for scenario in EXPECTED
        }
        for name, expected in EXPECTED.items():
            assert reports[name]["status"] == expected, (name, reports[name])
        assert reports["covariate"]["windows"][0]["drift_alerts"] == ["wind_speed"]
        assert reports["label_delay"]["windows"][0]["quality"]["statistics"] is None
        refresh = reports["demand_shock"]["refresh"]
        assert refresh["approved"]
        assert isolated.active_version() == champion
        assert isolated.promote(refresh["candidate"]) == refresh["candidate"]
        assert isolated.rollback() == champion
    assert original.active_version() == champion
    atomic_write(state / "replay-summary.json", canonical_json(reports))
    print(
        json.dumps(
            {name: report["status"] for name, report in reports.items()},
            indent=2,
        )
    )
    print("Historical replay, gated promotion and rollback passed")


if __name__ == "__main__":
    main()
