"""Produce exact scenario tables and separate pseudorandom training streams."""

import csv
from dataclasses import dataclass, replace
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from robot_arm_rl.dynamics import PhysicalParams
from robot_arm_rl.reference import PeriodicReference

FIELDS = ("case_id", "path_id", "start_id", "m1_kg", "m2_kg", "b1_nm_s_rad",
          "b2_nm_s_rad", "mp_kg", "offset1_deg", "offset2_deg")
FILES = ("validation.csv", "test_starts.csv", "test_cases.csv")


def read_design(config_path):
    return json.loads(Path(config_path).read_text(encoding="utf-8"))["design"]


def _rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


class TrainingSampler:
    """Independent PCG64 streams for reset offset, masses and friction."""

    def __init__(self, design, nominal, seed, *, randomized):
        self.design, self.nominal, self.randomized = design, nominal, randomized
        self._start, self._mass, self._friction = (
            _rng(np.random.SeedSequence([seed, stream])) for stream in (101, 102, 103)
        )

    def options(self):
        offsets = self._start.uniform(*self.design["start_offset_deg"], size=2)
        plant = self.nominal
        if self.randomized:
            m1, m2 = self._mass.uniform(*self.design["mass_kg"], size=2)
            b1, b2 = self._friction.uniform(*self.design["friction_nm_s_rad"], size=2)
            plant = replace(plant, m1=float(m1), m2=float(m2), b1=float(b1), b2=float(b2))
        return {"physical_params": plant, "start_offset_deg": offsets}


@dataclass(frozen=True)
class Scenario:
    case_id: str
    path_id: str
    start_id: int
    values: tuple[float, float, float, float, float]
    offsets_deg: tuple[float, float]

    @property
    def key(self):
        return self.case_id, self.path_id, self.start_id

    def plant(self, nominal: PhysicalParams):
        return replace(nominal, **dict(zip(("m1", "m2", "b1", "b2", "mp"), self.values, strict=True)))


def reference_for(path_id, config_path):
    data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    params = data["reference"].copy()
    if path_id == "transfer":
        params["b_deg"] = data["design"]["transfer_end_deg"]
    elif path_id != "primary":
        raise ValueError(f"unknown reference path: {path_id}")
    return PeriodicReference(**params)


def _csv_bytes(fields, rows):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(fields)
    for row in rows:
        writer.writerow([format(v, ".17g") if isinstance(v, (float, np.floating)) else v for v in row])
    return out.getvalue().encode("utf-8")


def scenario_tables(design):
    validation_rng = _rng(design["validation_seed"])
    validation = []
    for i in range(1, design["validation_count"] + 1):
        m = validation_rng.uniform(*design["mass_kg"], size=2)
        friction = validation_rng.uniform(*design["friction_nm_s_rad"], size=2)
        offset = validation_rng.uniform(*design["start_offset_deg"], size=2)
        validation.append((f"V{i:02}", "primary", i, *m, *friction, 0.0, *offset))
    test_rng = _rng(design["test_start_seed"])
    starts = list(enumerate(
        test_rng.uniform(*design["start_offset_deg"], size=(design["test_start_count"], 2)), 1
    ))
    cases = [(case_id, path_id, i, *values, *offset)
             for case_id, values in design["test_parameters"].items()
             for path_id in ("primary", "transfer")
             for i, offset in starts]
    return {
        "validation.csv": _csv_bytes(FIELDS, validation),
        "test_starts.csv": _csv_bytes(("start_id", "offset1_deg", "offset2_deg"),
                                      [(i, *offset) for i, offset in starts]),
        "test_cases.csv": _csv_bytes(FIELDS, cases),
    }


def sha256(data: bytes):
    return hashlib.sha256(data).hexdigest()


def read_scenarios(path):
    scenarios = []
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("unexpected scenario CSV schema")
        for r in reader:
            case_id, path_id, start_id = r["case_id"], r["path_id"], int(r["start_id"])
            physical = tuple(float(r[k]) for k in FIELDS[3:8])
            offsets = tuple(float(r[k]) for k in FIELDS[8:])
            if not case_id or path_id not in {"primary", "transfer"} or start_id <= 0:
                raise ValueError("invalid scenario identifiers")
            if not np.isfinite((*physical, *offsets)).all():
                raise ValueError("nonfinite scenario values")
            scenarios.append(Scenario(case_id, path_id, start_id, physical, offsets))
    if len({s.key for s in scenarios}) != len(scenarios):
        raise ValueError("duplicate scenario key")
    return scenarios
