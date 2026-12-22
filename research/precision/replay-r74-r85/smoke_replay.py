"""Verify the released source and optional restored entry points without new runs."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from restore_replay import HERE, read_source_manifest


def call(args, *, cwd, search, config):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=config)
    env.pop("PYTHONPATH", None)
    if search:
        env["PYTHONPATH"] = os.pathsep.join(map(str, search))
    env.pop("PYTHONOPTIMIZE", None)
    subprocess.run([sys.executable, *args], cwd=cwd, env=env, check=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, help="Optional verified staged R82–R85 tree")
    args = parser.parse_args()
    records = list(read_source_manifest())
    for path, data in records:
        if path.endswith(".py"):
            compile(data, path, "exec", dont_inherit=True)
    src = HERE.parents[2] / "src"
    code = (
        "import queue82; "
        "expected={'d0','d1','d2','rising','falling','bounce'}; "
        "assert set(queue82.algebra_fixture())==expected; "
        "print('R82 queue: 6 algebra fixtures passed (no plant runs).')"
    )
    with tempfile.TemporaryDirectory(prefix="replay-smoke-") as config:
        call(["-c", code], cwd=HERE, search=[HERE / "work/r82", src], config=config)
        if args.workspace:
            work = args.workspace.resolve()
            for filename in (
                "r82/run_checked_v3.py", "r83/run_checked_r83_v2.py",
                "r84/run_checked_r84.py", "r85/run_r85.py",
            ):
                if not (work / filename).is_file():
                    parser.error(f"Missing restored source: {filename}")
                call([filename, "--help"], cwd=work, search=[], config=config)
            code = (
                "import run_r85 as r; import launch_r82; "
                "assert r.frozen()['version']==r.VERSION and r.fixture_lock()['qualified']; "
                "assert r.dev_lock()['version']==r.VERSION; "
                "assert launch_r82.legacy is launch_r82.runner.b.r50; "
                "assert not (r.D/'test-lock.json').exists() and not (r.D/'test-fits.json').exists(); "
                "print('Exact R82 launch alias, R85 locks and unopened bank verified.')"
            )
            call(["-c", code], cwd=work, search=[work / "r85"], config=config)
    print(f"Verified {len(records)} archived text files (no new simulation cases).")


if __name__ == "__main__":
    main()

