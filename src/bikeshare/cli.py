from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from bikeshare.data import atomic_write, fetch_snapshot
from bikeshare.drift import reference_profile
from bikeshare.monitor import evaluate, write_report
from bikeshare.refresh import InsufficientEvidence, train_challenger
from bikeshare.registry import Registry, canonical_json
from bikeshare.replay import SCENARIOS, run_replay
from bikeshare.store import Store
from bikeshare.train import train_snapshot

LOG = logging.getLogger("bikeshare")


def revision() -> str:
    if value := os.getenv("BIKESHARE_CODE_REVISION"):
        return value
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def iso_timestamp(value: str) -> datetime:
    moment = datetime.fromisoformat(value)
    if moment.tzinfo is None:
        raise argparse.ArgumentTypeError("supply a timestamp with a UTC offset")
    return moment


def monitor_once(
    registry: Registry,
    store: Store,
    state: Path,
    moment: datetime,
    refresh: bool,
) -> dict:
    bundle = registry.load(registry.active_version())
    report = evaluate(bundle, store, moment)
    if refresh and report["status"] == "retrain_recommended":
        marker = state / "last-refresh.json"
        key = [bundle.version, report["windows"][0]["end_exclusive"]]
        previous = json.loads(marker.read_bytes()) if marker.exists() else {}
        if previous.get("key") == key:
            report["refresh"] = previous["result"]
        else:
            try:
                candidate = train_challenger(registry, bundle, store, report, revision())
            except InsufficientEvidence as error:
                report["refresh"] = {"waiting": str(error)}
            else:
                result = {
                    "candidate": candidate.version,
                    "approved": candidate.evidence["approved"],
                }
                atomic_write(marker, canonical_json({"key": key, "result": result}))
                report["refresh"] = result
    write_report(state, report)
    return report


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Operate the Bikeshare Demand Pipeline")
    root.add_argument("--state", type=Path, default=Path(os.getenv("BIKESHARE_STATE", "var")))
    root.add_argument("--registry", type=Path, default=os.getenv("BIKESHARE_REGISTRY"))
    commands = root.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="verify and extract the pinned UCI snapshot")
    fetch.add_argument("--archive", type=Path, help="optional local copy of the same UCI ZIP")
    train = commands.add_parser("train", help="train and evaluate a bootstrap candidate")
    train.add_argument("--csv", type=Path)
    train.add_argument("--activate", action="store_true", help="activate an approved initial model")
    monitor = commands.add_parser("monitor", help="evaluate completed forecast weeks")
    monitor.add_argument("--as-of", type=iso_timestamp)
    monitor.add_argument("--refresh", action="store_true", help="train a gated challenger")
    watch = commands.add_parser("watch", help="run the monitoring worker")
    watch.add_argument("--interval", type=int, default=300)
    watch.add_argument("--refresh", action="store_true")
    replay = commands.add_parser("replay", help="replay one of four historical stress scenarios")
    replay.add_argument("scenario", choices=SCENARIOS)
    replay.add_argument("--csv", type=Path)
    promote = commands.add_parser("promote", help="activate an approved candidate")
    promote.add_argument("version")
    inspect = commands.add_parser("inspect", help="show the active or selected model manifest")
    inspect.add_argument("version", nargs="?")
    commands.add_parser("rollback", help="restore the previous champion")
    return root


def run(args: argparse.Namespace) -> dict:
    state = args.state
    registry = Registry(args.registry or state / "registry")
    source = getattr(args, "csv", None) or state / "data" / "hour.csv"
    command = args.command
    if command == "fetch":
        return {"csv": str(source), "sha256": fetch_snapshot(source, args.archive)}
    if command == "train":
        model, evidence, reference_inputs, reference_predictions = train_snapshot(source)
        bundle = registry.publish(
            model,
            evidence
            | {
                "code_revision": revision(),
                "drift": reference_profile(reference_inputs, reference_predictions),
            },
        )
        active = None
        if args.activate:
            if not bundle.evidence["approved"]:
                raise ValueError("bootstrap candidate did not pass the quality gate")
            try:
                active = registry.active_version()
            except FileNotFoundError:
                active = registry.promote(bundle.version)
        return {"version": bundle.version, "active": active, **bundle.evidence}
    if command == "inspect":
        bundle = registry.load(args.version or registry.active_version())
        return {"version": bundle.version, **bundle.evidence}
    if command == "promote":
        return {"active": registry.promote(args.version)}
    if command == "rollback":
        return {"active": registry.rollback()}
    if command == "replay":
        return run_replay(
            source, state / "replays" / args.scenario, registry, args.scenario, revision()
        )
    store = Store(state / "events.sqlite3")
    store.initialize()
    if command == "monitor":
        return monitor_once(registry, store, state, args.as_of or datetime.now(UTC), args.refresh)
    if args.interval < 10:
        raise ValueError("watch interval must be at least 10 seconds")
    while True:
        try:
            report = monitor_once(registry, store, state, datetime.now(UTC), args.refresh)
            LOG.info(
                "monitor_run %s",
                json.dumps(
                    {key: report[key] for key in ("model_version", "status", "as_of")}
                    | {"refresh": report.get("refresh")}
                ),
            )
        except (OSError, ValueError, KeyError, sqlite3.Error):
            LOG.exception("monitor_run_failed")
        time.sleep(args.interval)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = parser()
    args = root.parse_args()
    try:
        result = run(args)
    except (OSError, ValueError, KeyError, sqlite3.Error) as error:
        root.exit(1, f"bikeshare: {error}\n")
    except KeyboardInterrupt:
        return
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
