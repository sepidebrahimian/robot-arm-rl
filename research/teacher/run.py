"""Exploratory comparison: direct torque behavior cloning vs genuine online DDPG.

Run: python -m robot_arm_rl.teacher_pilot --config configs/study.json --out ../pilot
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
import torch

from robot_arm_rl.controllers import load_controller
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.evaluate import run_episode
from robot_arm_rl.scenarios import Scenario
from robot_arm_rl.train import StudyTrainingEnv


class PilotDDPG(DDPG):
    """Fill replay with actor-plus-noise actions in both arms of the ablation."""

    def train(self, gradient_steps, batch_size=100):
        if self.num_timesteps > self.pilot_replay_warmup:
            super().train(gradient_steps, batch_size)


def _action_for_teacher(env, teacher):
    return teacher.command(env.state, env.reference.at(env.time_s))[1] / env.limits_nm


def teacher_samples(config, n, seed):
    """Teacher queried offline on perturbed reference states, not evaluation rollouts."""
    rng = np.random.default_rng(seed)
    env = DirectTorqueEnv(config)
    teacher = load_controller(config, env.nominal)
    ref = env.default_reference
    x, y = [], []
    for _ in range(n):
        target = ref.at(rng.uniform(0, 4))
        regime = rng.choice(3, p=[.6, .3, .1])
        q_delta = rng.uniform(-[.12, .25, .6][regime], [.12, .25, .6][regime], 2)
        speed_delta = rng.uniform(-[.65, 1.3, 3.0][regime], [.65, 1.3, 3.0][regime], 2)
        q, dq = target[0] + q_delta, target[1] + speed_delta
        obs = np.r_[q / np.pi, dq / 8, (target[0] - q) / np.pi,
                    (target[1] - dq) / 10, target[2] / 2]
        _, torque = teacher.command(np.r_[q, dq], target)
        x.append(obs)
        y.append(torque / env.limits_nm)
    return torch.tensor(np.asarray(x), dtype=torch.float32), torch.tensor(np.asarray(y), dtype=torch.float32)


def fit_teacher(actor, actor_target, config, seed, samples, epochs):
    X, Y = teacher_samples(config, samples, seed + 701101)
    Xv, Yv = teacher_samples(config, 1024, seed + 801101)
    opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    policy_mse = lambda a, b: (a-b).square().mean()
    with torch.no_grad():
        before = float(policy_mse(actor(Xv), Yv))
    shuffle = torch.Generator().manual_seed(seed + 162)
    for _ in range(epochs):
        for ii in torch.randperm(samples, generator=shuffle).split(256):
            loss = policy_mse(actor(X[ii]), Y[ii])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        after = float(policy_mse(actor(Xv), Yv))
    actor_target.load_state_dict(actor.state_dict())
    return {'normalized_teacher_action_mse_before': before,
            'normalized_teacher_action_mse_after': after,
            'teacher_samples': samples, 'teacher_label_epochs': epochs}


def parameter_delta(before, actor):
    after = torch.nn.utils.parameters_to_vector(actor.parameters()).detach()
    return float((before - after).abs().max())


def probe_rows(config: Path, seed: int, n: int):
    cfg = json.loads(config.read_text())["design"]
    rng = np.random.default_rng(seed)
    rows = []
    for i, offset in enumerate(rng.uniform(-2, 2, (n, 2)), 1):
        for k in ("B","C","D"):
            rows.append(Scenario(k, "primary", i, tuple(cfg["test_parameters"][k]), tuple(offset.tolist())))
    return rows


def metrics_rows(config, cases, actor, method, seed):
    env = DirectTorqueEnv(config)
    teacher = load_controller(config, env.nominal) if actor is None else None
    if actor is None:
        action = lambda o, e: _action_for_teacher(e, teacher)
    else:
        action = lambda o, _: actor.predict(o, deterministic=True)[0]
    out = []
    for c in cases:
        m = run_episode(env, config, c, action)
        row = dict(method=method, model_seed=seed, case=c.case_id, start=c.start_id)
        row.update(asdict(m))
        out.append(row)
    return out


def _model(config, seed, replay_warmup):
    torch.manual_seed(seed)
    env = StudyTrainingEnv(config, "randomized", seed)
    m = PilotDDPG("MlpPolicy", env, learning_rate=1e-4, policy_kwargs={"net_arch":[128,128]},
                  learning_starts=0, batch_size=128, train_freq=1, gradient_steps=1, tau=.005,
                  gamma=.99, buffer_size=100000,
                  action_noise=NormalActionNoise(np.zeros(2), np.full(2,.05)),
                  seed=seed, device="cpu", verbose=0)
    m.pilot_replay_warmup = replay_warmup
    return m


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["method"], r["model_seed"]), []).append(r)
    result = []
    for (method, seed), rr in groups.items():
        comp = [r for r in rr if r["complete"]]
        means = {k: (statistics.mean(r[k] for r in comp) if comp else None)
                 for k in ('joint_score_deg','effort_nm2_s','near_limit_pct')}
        result.append(dict(method=method, model_seed=seed, attempted=len(rr), completed=len(comp),
                           failures=len(rr)-len(comp), **means))
    keys = lambda r: (r['case'],r['start'])
    pairs = []
    for method, ref in [('teacher_actor','ct'),('warm_ddpg','teacher_actor'),('warm_ddpg','cold_ddpg'),('warm_ddpg','ct')]:
        for meth, seed in groups:
            if meth != method:
                continue
            left = {keys(r):r for r in groups[(method,seed)]}
            right = {keys(r):r for r in groups[(ref, None if ref=='ct' else seed)]}
            common=sorted(k for k in left.keys() & right.keys() if left[k]['complete'] and right[k]['complete'])
            diff=[left[k]['joint_score_deg']-right[k]['joint_score_deg'] for k in common]
            pairs.append(dict(method=method, ref=ref, model_seed=seed, shared_complete=len(diff),
                         delta_joint_score_deg=statistics.mean(diff) if diff else None))
    return {'aggregate': result, 'matched_complete_delta': pairs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--probe-seed', type=int, default=202601)
    p.add_argument('--starts', type=int, default=5)
    p.add_argument('--seeds', type=int, nargs='+', default=[11,22])
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--warmup', type=int, default=600)
    p.add_argument('--samples', type=int, default=12000)
    p.add_argument('--epochs', type=int, default=30)
    a = p.parse_args()
    if not (a.steps > a.warmup >= 128 and a.samples >= 256 and a.epochs>0 and a.starts>0
            and len(set(a.seeds)) == len(a.seeds)):
        p.error("need unique seeds, positive starts/epochs, samples >=256 and steps > warmup >=128")
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    t0 = time.monotonic()
    probe = probe_rows(a.config, a.probe_seed, a.starts)
    (a.out / "scenarios.json").write_text(json.dumps([asdict(c) for c in probe], indent=2))
    rows = metrics_rows(a.config, probe, None, "ct", None)
    worker_log = []
    for seed in a.seeds:
        for warm in [True, False]:
            actor = _model(a.config, seed, a.warmup)
            method = 'warm_ddpg' if warm else 'cold_ddpg'
            if warm:
                log = fit_teacher(actor.actor, actor.actor_target, a.config, seed, a.samples, a.epochs)
                rows.extend(metrics_rows(a.config, probe, actor, 'teacher_actor', seed))
                actor.save(a.out / f'teacher_actor-{seed}')
                print(f'teacher seed={seed} {log}', flush=True)
            else:
                log = {}
            before = torch.nn.utils.parameters_to_vector(actor.actor.parameters()).detach().clone()
            before_critic = torch.nn.utils.parameters_to_vector(actor.critic.parameters()).detach().clone()
            actor.learn(total_timesteps=a.steps)
            da, dc = parameter_delta(before, actor.actor), parameter_delta(before_critic, actor.critic)
            assert actor._n_updates == a.steps-a.warmup and da > 0 and dc > 0
            actor.save(a.out / f'{method}-{seed}')
            rows.extend(metrics_rows(a.config, probe, actor, method, seed))
            worker_log.append(dict(method=method, seed=seed, action_source='only direct actor with exploration noise during training', actual_gradient_updates=int(actor._n_updates),
                                   actor_max_abs_weight_change=da, critic_max_abs_weight_change=dc, **log))
            print(json.dumps(worker_log[-1]), flush=True)
    with (a.out / 'episodes.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    summary = summarize(rows)
    summary.update({'scope': 'exploratory fixed probe only; not independent held-out confirmation', 'torque_limits_Nm': [20,8],
                    'online_DDPG_decisions_each': a.steps,'replay_warmup_each': a.warmup,'model_seeds':a.seeds,
                    'wall_seconds':time.monotonic()-t0, 'config_sha256':hashlib.sha256(a.config.read_bytes()).hexdigest(),
                    'probe_seed':a.probe_seed,'raw_worker_evidence':worker_log})
    (a.out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2),flush=True)


if __name__ == '__main__':
    main()
