"""CPU-only DDPG training with validation-only checkpoint selection."""

import argparse
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import gymnasium
import numpy as np
import stable_baselines3
from stable_baselines3 import DDPG
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.noise import NormalActionNoise
import torch

from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.evaluate import run_episode
from robot_arm_rl.scenarios import TrainingSampler, read_design, read_scenarios, sha256


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class StudyTrainingEnv(DirectTorqueEnv):
    def __init__(self, path, group, seed):
        super().__init__(path)
        self.sampler = TrainingSampler(read_design(path), self.nominal, seed,
                                       randomized=group == "randomized")

    def reset(self, *, seed=None, options=None):
        opts = self.sampler.options()
        opts.update(options or {})
        return super().reset(seed=seed, options=opts)


class IndependentNoise(NormalActionNoise):
    """NormalActionNoise on its own independent PCG64 stream."""

    def __init__(self, std, seed):
        super().__init__(mean=np.zeros(2), sigma=np.full(2, std))
        self.generator = np.random.default_rng(np.random.SeedSequence([seed, 104]))

    def __call__(self):
        return self.generator.normal(self._mu, self._sigma).astype(self._dtype)


class TrainingTrace(BaseCallback):
    """Lightweight episode log and a few representative raw replay rows."""

    def __init__(self, *, retain_audit):
        super().__init__()
        self.samples, self.episodes, self.rows = {}, [], []
        self.retain_audit = retain_audit

    def _on_step(self):
        info = self.locals["infos"][0]
        is_done = bool(self.locals["dones"][0])
        timeout = bool(info.get("TimeLimit.truncated", False))
        kind = "timeout" if timeout else "failure" if is_done else "continuation"
        r = float(self.locals["rewards"][0])
        error = np.rad2deg(info["q_error_rad"])
        self.rows.append((r, float(error[0]), float(error[1]),
                          bool(np.max(np.abs(info["action_applied"])) >= 0.99)))
        if self.retain_audit and kind not in self.samples:
            if is_done:
                nxt = info["terminal_observation"]
            else:
                nxt = self.locals["new_obs"][0]
            self.samples[kind] = {
                "slot": int(self.model.replay_buffer.pos), "next": nxt.copy(),
                "obs": self.model._last_obs[0].copy(), "action": info["action_applied"].copy(),
                "torque_nm": info["torque_nm"].copy(), "reward": r,
                "done": is_done, "timeout": timeout, "step": int(self.num_timesteps),
            }
        if is_done:
            trace = np.asarray(self.rows, dtype=np.float64)
            self.episodes.append({
                "end_step": self.num_timesteps, "duration_s": info["time_s"], "steps": len(trace),
                "reason": info["end_reason"], "failure": not timeout, "reward": float(trace[:, 0].sum()),
                "prefix_rmse_deg": np.sqrt(np.mean(trace[:, 1:3]**2, axis=0)).tolist(),
                "near_limit_pct": float(100 * trace[:, 3].mean()),
            })
            self.rows = []
        return True

    def verify_buffer(self):
        buffer = self.model.replay_buffer
        audited = {}
        for kind, sample in self.samples.items():
            i = sample["slot"]
            np.testing.assert_allclose(buffer.actions[i, 0], sample["action"], rtol=0, atol=1e-7)
            np.testing.assert_allclose(sample["torque_nm"], sample["action"] * [20, 8],
                                       rtol=0, atol=1e-12)
            np.testing.assert_array_equal(buffer.observations[i, 0], sample["obs"])
            np.testing.assert_array_equal(buffer.next_observations[i, 0], sample["next"])
            np.testing.assert_allclose(buffer.rewards[i, 0], sample["reward"], rtol=0, atol=1e-7)
            assert bool(buffer.dones[i, 0]) == sample["done"]
            assert bool(buffer.timeouts[i, 0]) == sample["timeout"]
            batch = buffer._get_samples(np.array([i]))
            mask_done = float(batch.dones.cpu().numpy().item())
            assert mask_done == float(sample["done"] and not sample["timeout"])
            audited[kind] = {
                **{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in sample.items()},
                "after_sampling_done": mask_done,
                "buffer_next": buffer.next_observations[i, 0].tolist(),
                "buffer_action": buffer.actions[i, 0].tolist(),
                "buffer_reward": float(buffer.rewards[i, 0]),
            }
        return audited


def build_model(config, group, seed, settings, log_dir):
    torch.set_num_threads(settings["torch_threads"])
    torch.use_deterministic_algorithms(True)
    env = StudyTrainingEnv(config, group, seed)
    model = DDPG(
        settings["policy"], env, device=settings["device"], seed=seed,
        learning_rate=settings["learning_rate"], gamma=settings["gamma"], tau=settings["tau"],
        buffer_size=settings["buffer_size"], batch_size=settings["batch_size"],
        learning_starts=settings["learning_starts"], train_freq=(settings["train_frequency"], "step"),
        gradient_steps=settings["gradient_steps"], action_noise=IndependentNoise(settings["exploration_std"], seed),
        policy_kwargs={"net_arch": settings["hidden_layers"], "activation_fn": torch.nn.ReLU, "n_critics": 1},
        replay_buffer_kwargs={"handle_timeout_termination": True},
    )
    model.set_logger(configure(str(log_dir), ["csv"]))
    assert model.critic.n_critics == 1 and model.replay_buffer.handle_timeout_termination
    assert isinstance(model.actor.optimizer, torch.optim.Adam)
    return model


def policies_result(model, config, scenario):
    env = DirectTorqueEnv(config)
    paths = hashlib.sha256()

    def trace(_before, after, reward, term, trunc, info):
        paths.update(np.asarray(after, dtype="<f4").tobytes())
        paths.update(np.asarray([reward, term, trunc, *info["torque_nm"]], dtype="<f8").tobytes())

    result = run_episode(env, config, scenario, lambda obs, _: model.predict(obs, deterministic=True)[0],
                         on_step=trace)
    return asdict(result), paths.hexdigest()


def probe(model, config, validation):
    env = DirectTorqueEnv(config)
    a, _ = env.reset(seed=12, options={"start_offset_deg": [0, 0]})
    observations = np.stack((a, np.zeros(10, dtype=np.float32), np.linspace(-1, 1, 10, dtype=np.float32)))
    actions = model.predict(observations, deterministic=True)[0]
    episode, digest = policies_result(model, config, validation[0])
    if not np.isfinite(actions).all() or np.max(np.abs(actions)) > 1:
        raise RuntimeError("invalid actor output")
    return {"observations": observations.tolist(), "actions": actions.tolist(),
            "episode": episode, "episode_trace_sha256": digest}


def checkpoint_key(row):
    score = row["complete_mean_error_deg"]
    return (row["failure_count"], float("inf") if score is None else score, row["step"])


def select_checkpoint(rows):
    if not any(row["complete_mean_error_deg"] is not None for row in rows):
        return None
    return min(rows, key=checkpoint_key)


def _parameter_vector(module):
    return torch.cat([x.detach().flatten().cpu() for x in module.parameters()])


def _git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def train(args, settings):
    pilot = args.mode == "pilot"
    if args.seed not in ([settings["pilot_seed"]] if pilot else settings["training_seeds"]):
        raise SystemExit("seed is not specified for this mode")
    cfg = args.config
    config_sha = sha256(cfg.read_bytes())
    validation_file = cfg.parent / "validation.csv"
    manifest = json.loads((cfg.parent / "scenario_hashes.json").read_text())
    if sha256(validation_file.read_bytes()) != manifest["validation.csv"]:
        raise RuntimeError("validation file has changed")
    validation = read_scenarios(validation_file)
    if len(validation) != 12:
        raise RuntimeError("expected 12 frozen validation scenarios")
    root = args.run_root or Path("runs") / (settings["study_id"] + ("-pilot" if pilot else ""))
    output = root / args.group / str(args.seed)
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir()
    git_head = _git("rev-parse", "HEAD")
    if pilot:
        study_commit = None
    else:
        study_commit = _git("log", "--diff-filter=A", "-n", "1", "--format=%H", "--", "reports/stages/S06.md")
        if not study_commit:
            raise RuntimeError("full training requires the committed S06 protocol")
        subprocess.run(["git", "diff", "--exit-code", study_commit, "--", "src", "configs"], check=True)
    metadata = {
        "group": args.group, "seed": args.seed, "mode": args.mode, "study_id": root.name,
        "state": "running", "source_commit": git_head, "study_commit": study_commit,
        "config_sha256": config_sha, "validation_sha256": manifest["validation.csv"],
        "platform": platform.system() + " " + platform.machine(), "python": platform.python_version(),
        "versions": {"numpy": np.__version__, "gymnasium": gymnasium.__version__,
                     "stable_baselines3": stable_baselines3.__version__, "torch": torch.__version__},
        "device": settings["device"], "torch_threads": settings["torch_threads"],
        "ddpg_signature": str(inspect.signature(DDPG)), "command": ["python", "-m", "robot_arm_rl.train", *sys.argv[1:]],
    }
    save_json(output / "run.json", metadata)
    model = build_model(cfg, args.group, args.seed, settings, output)
    initial_actor, initial_critic = _parameter_vector(model.actor), _parameter_vector(model.critic)
    cb = TrainingTrace(retain_audit=pilot)
    budget = settings["pilot_timesteps" if pilot else "full_timesteps"]
    increment = settings["checkpoint_interval"]
    if budget % increment:
        raise RuntimeError("training budget must align with checkpoint interval")
    history = []
    total_start = time.monotonic()
    for step in range(increment, budget + 1, increment):
        start = time.monotonic()
        model.learn(total_timesteps=increment, reset_num_timesteps=False, callback=cb, log_interval=1)
        fit_seconds = time.monotonic() - start
        assert model.num_timesteps == step
        assert model._n_updates == max(0, step - settings["learning_starts"])
        path = checkpoints / f"{step:06}.zip"
        tmp = checkpoints / f"{step:06}.tmp.zip"
        model.save(tmp)
        tmp.replace(path)
        vstart = time.monotonic()
        rows = []
        for scenario in validation:
            outcome = run_episode(DirectTorqueEnv(cfg), cfg, scenario,
                                  lambda obs, _: model.predict(obs, deterministic=True)[0])
            rows.append({"case_id": scenario.case_id, **asdict(outcome)})
        scores = [row["joint_score_deg"] for row in rows if row["complete"]]
        record = {"step": step, "model": path.relative_to(output).as_posix(), "model_sha256": sha256(path.read_bytes()),
                  "failure_count": len(rows) - len(scores),
                  "complete_mean_error_deg": float(np.mean(scores)) if scores else None,
                  "fit_seconds": fit_seconds, "validation_seconds": time.monotonic() - vstart,
                  "updates": model._n_updates, "validation": rows}
        history.append(record)
        save_json(output / "selection.json", {"checkpoints": history, "selected": select_checkpoint(history)})
        save_json(output / "episodes.json", cb.episodes)
        print(f"{args.group} seed={args.seed} step={step} updates={model._n_updates} "
              f"validation_failures={record['failure_count']}/12 fit={fit_seconds:.2f}s", flush=True)
    last_actor, last_critic = _parameter_vector(model.actor), _parameter_vector(model.critic)
    if not all(torch.isfinite(v).all() for v in (last_actor, last_critic)):
        raise RuntimeError("nonfinite trainable weights")
    changes = [float((a - b).abs().max()) for a, b in ((last_actor, initial_actor), (last_critic, initial_critic))]
    if min(changes) <= 0:
        raise RuntimeError("actor or critic did not change")
    selected = select_checkpoint(history)
    candidate = output / (selected or history[-1])["model"]
    current = model if candidate == path else DDPG.load(candidate, device="cpu")
    snapshot = probe(current, cfg, validation)
    fresh = subprocess.run([sys.executable, "-m", "robot_arm_rl.train", "--config", str(cfg),
                            "--probe-model", str(candidate)], check=True, text=True, capture_output=True)
    recovered = json.loads(fresh.stdout)
    np.testing.assert_allclose(recovered["actions"], snapshot["actions"], atol=1e-5, rtol=0)
    if snapshot["episode_trace_sha256"] != recovered["episode_trace_sha256"]:
        raise RuntimeError("fresh process did not reproduce the trajectory")
    if pilot:
        save_json(output / "replay_audit.json", cb.verify_buffer())
    save_json(output / "reload_probe.json", snapshot)
    metadata.update(state="complete", elapsed_s=time.monotonic() - total_start, decisions=model.num_timesteps,
                    updates=model._n_updates, max_abs_actor_change=changes[0], max_abs_critic_change=changes[1],
                    peak_memory_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    disk_bytes=sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
                    selected_step=selected["step"] if selected else None, episode_count=len(cb.episodes))
    save_json(output / "run.json", metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/study.json"))
    parser.add_argument("--group", choices=("nominal", "randomized"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--mode", choices=("pilot", "full"))
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--probe-model", type=Path)
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())["training"]
    if args.probe_model:
        torch.set_num_threads(settings["torch_threads"])
        rows = read_scenarios(args.config.parent / "validation.csv")
        net = DDPG.load(args.probe_model, device="cpu")
        print(json.dumps(probe(net, args.config, rows), allow_nan=False))
        return
    if None in (args.group, args.seed, args.mode):
        parser.error("--group, --seed and --mode are required for training")
    train(args, settings)


if __name__ == "__main__":
    main()
