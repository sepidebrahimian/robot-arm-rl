from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys

import pytest

from robot_arm_rl.config import METHOD_IDS, load_timing

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/study.json"


def test_installed_package_and_study_clock():
    timing = load_timing(CONFIG)
    assert timing.physics_step_s == Decimal("0.002")
    assert timing.physics_steps_per_decision == 10
    assert timing.decisions_per_episode == 200
    assert timing.physics_step_s * 2000 == timing.episode_duration_s


@pytest.mark.parametrize(("key", "value", "message"), [
    ("physics_step_s", 0.003, "decision period must be an integer multiple"),
    ("episode_duration_s", 4.01, "episode duration must be an integer multiple"),
    ("physics_step_s", 0, "finite positive durations"),
    ("decision_period_s", True, "must be JSON numbers"),
])
def test_load_rejects_bad_time_grid(tmp_path, key, value, message):
    config = json.loads(CONFIG.read_text())
    config["timing"][key] = value
    bad = tmp_path / "study.json"
    bad.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=message):
        load_timing(bad)


def test_cli_from_outside_checkout(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "robot_arm_rl", "--config", str(CONFIG)],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    manifest = json.loads(result.stdout)
    assert manifest["method_ids"] == list(METHOD_IDS)
    assert manifest["physics_steps_per_decision"] == 10
    assert manifest["decisions_per_episode"] == 200
