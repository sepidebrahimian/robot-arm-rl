import json
from pathlib import Path

import numpy as np
from stable_baselines3 import DDPG

from robot_arm_rl.scenarios import read_scenarios
from robot_arm_rl.train import TrainingTrace, build_model, probe, select_checkpoint

CFG = Path(__file__).resolve().parents[1] / "configs/study.json"


def test_validation_checkpoint_selection():
    def row(step, failures, score):
        return dict(step=step, failure_count=failures, complete_mean_error_deg=score)

    assert select_checkpoint([row(5000, 12, None), row(10000, 12, None)]) is None
    rows = [row(10000, 1, 0.1), row(5000, 0, 0.7), row(15000, 0, 0.7), row(20000, 0, 0.8)]
    assert select_checkpoint(rows)["step"] == 5000
    assert select_checkpoint(rows + [row(25000, 0, 0.6)])["step"] == 25000


def test_actual_sb3_replay_and_weights_on_short_horizon(tmp_path):
    cfg = tmp_path / "study.json"
    d = json.loads(CFG.read_text())
    d["timing"]["episode_duration_s"] = 0.02
    cfg.write_text(json.dumps(d))
    settings = {**d["training"], "learning_starts": 0, "batch_size": 4, "buffer_size": 40}
    model = build_model(cfg, "nominal", 101, settings, tmp_path / "log")
    state = next(model.actor.parameters()).detach().clone()
    critic = next(model.critic.parameters()).detach().clone()
    cb = TrainingTrace(retain_audit=True)
    model.learn(total_timesteps=4, callback=cb)
    assert model._n_updates == 4
    assert (state != next(model.actor.parameters())).any().item()
    assert (critic != next(model.critic.parameters())).any().item()
    audited = cb.verify_buffer()["timeout"]
    assert audited["done"] and audited["timeout"] and audited["after_sampling_done"] == 0
    model.save(tmp_path / "model.zip")
    replayed = DDPG.load(tmp_path / "model.zip", device="cpu")
    scenario = read_scenarios(CFG.parent / "validation.csv")
    a, b = probe(model, cfg, scenario), probe(replayed, cfg, scenario)
    np.testing.assert_array_equal(a["actions"], b["actions"])
    assert a["episode_trace_sha256"] == b["episode_trace_sha256"]
