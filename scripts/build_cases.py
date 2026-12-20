"""Create or verify exact bytes of the fixed scenario tables; never roll out policies."""

import argparse
import json
from pathlib import Path

from robot_arm_rl.scenarios import read_design, read_scenarios, scenario_tables, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/study.json"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    folder = args.config.parent
    tables = scenario_tables(read_design(args.config))
    hashes = {}
    for name, data in tables.items():
        path = folder / name
        if args.verify:
            if path.read_bytes() != data:
                raise SystemExit(f"table differs from deterministic generation: {name}")
        else:
            path.write_bytes(data)
        hashes[name] = sha256(data)
    for name in ("validation.csv", "test_cases.csv"):
        read_scenarios(folder / name)
    manifest = json.dumps(hashes, sort_keys=True, indent=2) + "\n"
    manifest_path = folder / "scenario_hashes.json"
    if args.verify:
        if manifest_path.read_text() != manifest:
            raise SystemExit("manifest hashes differ from the current deterministic tables")
    else:
        manifest_path.write_text(manifest)
    print(manifest, end="")


if __name__ == "__main__":
    main()
