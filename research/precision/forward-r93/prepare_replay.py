"""Verify R93 source or restore original local archives; never launch a study."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
COMPACT = "R93-results-and-replay.zip"
PROTOCOL = "R93-protocol-frozen.zip"
INDEX = "R93-durable-archive-manifest.json"
PREFLIGHT = "R93-preflight.zip"
DEV_FIT = "R93-dev-shared-fit.zip"
DEV_SELECTION = "R93-dev-dose-selection.zip"
LOCK = "R93-test-locked.zip"
FIT = "R93-test-shared-fit.zip"
HASHES = {
    COMPACT: "428d4d268f85392b5bdf5c640c9a22cf17c284ff69719520c395efa37d427ab1",
    PROTOCOL: "cc686815b9690642f0ad1583fd007f65c14f799297134f7eea0ed8f7bf308571",
    INDEX: "847395ed35566a868d697caebcabe89d52829430453286e65be5edf9b48c9e43",
    PREFLIGHT: "a8b123099a1d3294c498d66b7cdf6b2eb463910d73b69a6dbbe26c5e3b319130",
    DEV_FIT: "e9e6795e123dbf0c176afa03d7078ddcbcc27b60ea3091b24e60b94369e14dab",
    DEV_SELECTION: "eaa1f08f63b508ab67cae7abf7ba1c3137d52315193d0d8507d8be5684651dd4",
    LOCK: "a7803ff86b5127667c582e06a699eb41580ca939ea1694d98811585bb9299742",
    FIT: "4a0e56e6f4f9cf6735655ed75d7d571c0e05c6dc725485bd553bb6f4f5ae997f",
}
SOURCE = {"analysis93.py", "controller93.py", "plant93.py", "replay93.py",
          "run_r93.py", "PROTOCOL.md", "REPLAY.md"}
ORIGINAL_PROTOCOL_SHA = "aba2b28cb357f1b659c732f86936dd892501ae6d8d6216ccb9c7736519b1f428"


def digest(blob):
    return sha256(blob).hexdigest()


def checked(name, blob):
    if digest(blob) != HASHES[name]:
        raise ValueError(f"{name} differs from the original archive")
    return blob


def check_source():
    sources = json.loads((HERE / "SOURCE-SHA256.json").read_text())
    if set(sources) != SOURCE:
        raise ValueError("Unexpected public R93 source and protocol set")
    for name, h in sources.items():
        blob = (HERE / name).read_bytes()
        if digest(blob) != h:
            raise ValueError(f"{name} differs from the versioned public source")
        if name.endswith(".py"):
            compile(blob, name, "exec", dont_inherit=True)
    return sources


def restore_raw(archives, save):
    index = json.loads(checked(INDEX, (archives / INDEX).read_bytes()))
    if index["compact"]["sha256"] != HASHES[COMPACT]:
        raise ValueError("Raw manifest does not describe this compact archive")
    rows = index["raw_route_delay"]
    expected = {f"R93-{phase}-block-{k:02d}.zip"
                for phase, count in (("fixture", 2), ("dev", 6), ("test", 18)) for k in range(count)}
    if {r["name"] for r in rows} != expected or len(rows) != len(expected):
        raise ValueError("Unexpected shard list in original raw manifest")
    raw_dir = archives / "raw-routes"
    if not raw_dir.is_dir():
        raw_dir = archives
    for row in rows:
        name = row["name"]
        blob = (raw_dir / name).read_bytes()
        if len(blob) != row["bytes"] or digest(blob) != row["sha256"] or row["sha256"] != row["verified_drive_sha256"]:
            raise ValueError(f"{name} differs from its original indexed bytes")
        save(name, blob)


def helper(name):
    spec = spec_from_file_location(name + "_replay", HERE.parent / ("forward-" + name) / "prepare_replay.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def restore(work, archives, with_raw, sources):
    r92, old = map(helper, ("r92", "r86"))
    # R93 verifies the predecessor compact bytes and its exact inherited sources.
    r92.restore(work, archives, False, r92.check_source())
    r92_pack = r92.checked(r92.COMPACT, (archives / r92.COMPACT).read_bytes())
    old.write_once(work, "r92/" + r92.COMPACT, r92_pack)

    def save(rel, blob):
        old.write_once(work, "r93/" + rel, blob)

    with old.open_mem(checked(COMPACT, (archives / COMPACT).read_bytes())) as z:
        for name in (PROTOCOL, PREFLIGHT, DEV_FIT, DEV_SELECTION, LOCK, FIT):
            blob = checked(name, z.read(name))
            save(name, blob)
            with old.open_mem(blob) as nested:
                for rel in nested.namelist():
                    if name == PROTOCOL or rel.startswith("run/"):
                        save(rel, nested.read(rel))
                    else:
                        raise ValueError(f"Unexpected member {rel} in {name}")
        for kind in ("frozen", "preflight", "dev-fit", "dev-selection", "lock", "test-fit"):
            name = f"run/durable-{kind}.json"
            save(name, z.read(name))
    for name, h in sources.items():
        expected = ORIGINAL_PROTOCOL_SHA if name == "PROTOCOL.md" else h
        if digest((work / "r93" / name).read_bytes()) != expected:
            raise ValueError(f"{name} differs from the original frozen source")
    if with_raw:
        restore_raw(archives, save)


def smoke(work):
    with TemporaryDirectory(prefix="r93-mpl-") as mpl:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=mpl)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONOPTIMIZE", None)
        subprocess.run([sys.executable, "-B", "r93/run_r93.py", "--help"], cwd=work, env=env, check=True)
        code = (
            "import sys; sys.path.insert(0,'r93'); import run_r93 as r; "
            "record=r.frozen(); r.durable('test-fit'); "
            "pre=r.load(r.D/'fixture-lock.json'); assert pre['qualified'] and pre['no_holdout_fit_or_physics']; "
            "assert pre['frozen_sha']==r.sha(r.D/'frozen.json') and pre['exact_R86_step_sham_native_policy_holds']==12800; "
            "assert pre['exact_static_dose_088_native_holds']==19200; "
            "assert record['expected_dev_physics']==864 and record['expected_holdout_physics']==3456; "
            "assert r.g.ROLE==('filter80','hard_reset','graded','static_dose'); "
            "assert not (r.D/'R93-summary.json').exists(); "
            "print('R93 launcher, predecessor hashes, and archived fixture/dev/holdout/fit locks verified; no runner stages executed.')"
        )
        subprocess.run([sys.executable, "-B", "-c", code], cwd=work, env=env, check=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--check-source", action="store_true", help="Check the tracked source files and protocol")
    p.add_argument("--archives", type=Path, help="Local directory with owner-authorized unchanged archives")
    p.add_argument("--workspace", type=Path, help="New destination outside the Git clone")
    p.add_argument("--raw-audit", action="store_true", help="Stage existing raw route/delay files without auditing")
    p.add_argument("--smoke", action="store_true", help="Load the checked entry point and verify original locks")
    args = p.parse_args()
    try:
        sources = check_source()
        if args.check_source:
            print(f"Verified {len(sources)} public R93 source and protocol files.")
            return
        if not args.archives or not args.workspace:
            raise ValueError("--archives and --workspace are required")
        target = args.workspace.resolve()
        if not target.parent.is_dir() or target.exists() or target == REPO or REPO in target.parents:
            raise ValueError("--workspace must be a new directory outside the clone with an existing parent")
        sys.dont_write_bytecode = True
        with TemporaryDirectory(prefix="r93-stage-", dir=target.parent) as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            restore(work, args.archives.resolve(), args.raw_audit, sources)
            if args.smoke:
                smoke(work)
            if target.exists():
                raise ValueError("--workspace already exists")
            work.rename(target)
        print(f"Restored owner-authorized R93 replay tree to {target} (no new experiment)")
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
        p.exit(1, f"R93 replay staging stopped: {error}\n")


if __name__ == "__main__":
    main()
