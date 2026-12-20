"""Inspect the study configuration using the installed package."""

import argparse
import json

from robot_arm_rl.config import METHOD_IDS, load_timing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to the study JSON")
    args = parser.parse_args()
    try:
        timing = load_timing(args.config)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "method_ids": METHOD_IDS,
        "physics_step_s": float(timing.physics_step_s),
        "decision_period_s": float(timing.decision_period_s),
        "episode_duration_s": float(timing.episode_duration_s),
        "physics_steps_per_decision": timing.physics_steps_per_decision,
        "decisions_per_episode": timing.decisions_per_episode,
    }, indent=2))


if __name__ == "__main__":
    main()
