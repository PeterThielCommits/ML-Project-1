from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from datetime import date
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated
from urllib.request import urlopen
from zipfile import ZipFile

from pydantic import BaseModel, ConfigDict, Field

DATA_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
ARCHIVE_SHA256 = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
REQUIRED = {"dteday", "hr", "holiday", "weathersit", "temp", "hum", "windspeed", "cnt"}
MAX_ARCHIVE_BYTES = 2_000_000
MAX_CSV_BYTES = 4_000_000

Normalized = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
RentalCount = Annotated[int, Field(strict=True, ge=0, le=1_000_000)]


class ForecastInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    service_date: date = Field(ge=date(2000, 1, 1), le=date(2100, 12, 31))
    hour: int = Field(strict=True, ge=0, le=23)
    holiday: bool = Field(strict=True)
    weather: int = Field(strict=True, ge=1, le=4)
    temperature: Normalized
    humidity: Normalized
    wind_speed: Normalized

    @property
    def working_day(self) -> bool:
        return self.service_date.weekday() < 5 and not self.holiday


class LabeledHour(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    features: ForecastInput
    rentals: RentalCount


@dataclass(frozen=True)
class TimeSplit:
    train: list[LabeledHour]
    selection: list[LabeledHour]
    calibration: list[LabeledHour]
    holdout: list[LabeledHour]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.close()
            temporary.chmod(0o644)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def fetch_snapshot(destination: Path, archive: Path | None = None) -> str:
    if archive is None:
        with urlopen(DATA_URL, timeout=30) as response:
            raw = response.read(MAX_ARCHIVE_BYTES + 1)
    else:
        with archive.open("rb") as source:
            raw = source.read(MAX_ARCHIVE_BYTES + 1)
    if len(raw) > MAX_ARCHIVE_BYTES or sha256(raw) != ARCHIVE_SHA256:
        raise ValueError("UCI source archive does not match the pinned SHA-256")
    with ZipFile(BytesIO(raw)) as zipped:
        info = zipped.getinfo("hour.csv")
        if info.file_size > MAX_CSV_BYTES:
            raise ValueError("hour.csv exceeds the snapshot size limit")
        data = zipped.read(info)
    atomic_write(destination, data)
    return sha256(data)


def load_hourly(path: Path) -> list[LabeledHour]:
    result: list[LabeledHour] = []
    seen: set[tuple[date, int]] = set()
    with path.open(encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle, strict=True)
        if rows.fieldnames is None or not REQUIRED.issubset(rows.fieldnames):
            raise ValueError(f"hour.csv must include {sorted(REQUIRED)}")
        if len(set(rows.fieldnames)) != len(rows.fieldnames):
            raise ValueError("duplicate CSV column")
        for line, row in enumerate(rows, 2):
            try:
                if None in row or row["holiday"] not in {"0", "1"}:
                    raise ValueError("invalid row width or holiday flag")
                features = ForecastInput(
                    service_date=date.fromisoformat(row["dteday"]),
                    hour=int(row["hr"]),
                    holiday=row["holiday"] == "1",
                    weather=int(row["weathersit"]),
                    temperature=float(row["temp"]),
                    humidity=float(row["hum"]),
                    wind_speed=float(row["windspeed"]),
                )
                key = features.service_date, features.hour
                if key in seen:
                    raise ValueError(f"duplicate local hour {key}")
                result.append(LabeledHour(features=features, rentals=int(row["cnt"])))
                seen.add(key)
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid data on row {line}: {error}") from error
    if not result:
        raise ValueError("empty hourly dataset")
    return sorted(result, key=lambda row: (row.features.service_date, row.features.hour))


def split_snapshot(rows: list[LabeledHour]) -> TimeSplit:
    selection_start = date(2012, 6, 1)
    calibration_start = date(2012, 8, 1)
    holdout_start = date(2012, 9, 1)
    split = TimeSplit(
        train=[row for row in rows if row.features.service_date < selection_start],
        selection=[
            row for row in rows if selection_start <= row.features.service_date < calibration_start
        ],
        calibration=[
            row for row in rows if calibration_start <= row.features.service_date < holdout_start
        ],
        holdout=[row for row in rows if row.features.service_date >= holdout_start],
    )
    if not all((split.train, split.selection, split.calibration, split.holdout)):
        raise ValueError("snapshot must cover all four experiment periods")
    return split
