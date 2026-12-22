"""Verify R91 source or restore original local archives; never launch a study."""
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
COMPACT = "R91-results-and-replay.zip"
PROTOCOL = "R91-protocol-frozen.zip"
INDEX = "R91-durable-archive-manifest.json"
PREFLIGHT = "R91-preflight.zip"
LOCK = "R91-test-locked.zip"
FIT = "R91-test-shared-fit.zip"
HASHES = {
    COMPACT: "6855177e25a53cf01bf95812ff303c8c7e3349e717003ea41ecc492e8ea672ef",
    PROTOCOL: "00bf601387e677347a9480cb94c34b2f555dc9dc25a9c94309a2ba2a12d2182b",
    INDEX: "8e5fe1ed7d373eb2398ff081c30277f0201c8182489bad08287122cc1c761f5d",
    PREFLIGHT: "36d436143c3d4c86474f5cdde58e4f36255bf7ab8b8ac59f4d25f9041325a802",
    LOCK: "5e846a4623b5016dbef0da3d4e9786a5d4988cfb43fc1104eb56d81e8d4feaa0",
    FIT: "35573c0ff0515d8036b50a27c431a4725eee033102f41ebbe0d9aff83f6384cd",
}
SOURCE = {"analysis91.py", "run_r91.py", "passive91.py", "PROTOCOL.md", "REPLAY.md"}
ORIGINAL_PROTOCOL_SHA = "92f064688ee462f05b60de59c67608bd65c427a0ab4e7eaeb52405b07d35c000"


def digest(blob):
    return sha256(blob).hexdigest()


def checked(name, blob):
    if digest(blob) != HASHES[name]:
        raise ValueError(f"{name} differs from the original archive")
    return blob


def check_source():
    sources = json.loads((HERE / "SOURCE-SHA256.json").read_text())
    if set(sources) != SOURCE:
        raise ValueError("Unexpected public R91 source and protocol set")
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
    expected = {f"R91-test-block-{k:02d}.zip" for k in range(18)}
    if {r["name"] for r in rows} != expected or len(rows) != len(expected):
        raise ValueError("Unexpected shard list in original raw manifest")
    raw_dir = archives / "raw-routes"
    if not raw_dir.is_dir():
        raw_dir = archives
    for row in rows:
        name = row["name"]
        blob = (raw_dir / name).read_bytes()
        if len(blob) != row["bytes"] or digest(blob) != row["sha256"]:
            raise ValueError(f"{name} differs from its original indexed bytes")
        save(name, blob)


def helper(name):
    spec = spec_from_file_location(name + "_replay", HERE.parent / ("forward-" + name) / "prepare_replay.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def restore(work, archives, with_raw, sources):
    r90, old = map(helper, ("r90", "r86"))
    # R91 verifies the predecessor compact bytes and its exact inherited sources.
    r90.restore(work, archives, False, r90.check_source())
    r90_pack = r90.checked(r90.COMPACT, (archives / r90.COMPACT).read_bytes())
    old.write_once(work, "r90/" + r90.COMPACT, r90_pack)

    def save(rel, blob):
        old.write_once(work, "r91/" + rel, blob)

    with old.open_mem(checked(COMPACT, (archives / COMPACT).read_bytes())) as z:
        for name in (PROTOCOL, PREFLIGHT, LOCK, FIT):
            blob = checked(name, z.read(name))
            save(name, blob)
            with old.open_mem(blob) as nested:
                for rel in nested.namelist():
                    if name == PROTOCOL or rel.startswith("run/"):
                        save(rel, nested.read(rel))
                    elif name == PREFLIGHT and rel == "raw/R91-fixture-block-00.zip":
                        save(rel.removeprefix("raw/"), nested.read(rel))
                    else:
                        raise ValueError(f"Unexpected member {rel} in {name}")
        for name in ("run/durable-frozen.json", "run/durable-lock.json", "run/durable-fit.json"):
            save(name, z.read(name))
    for name, h in sources.items():
        expected = ORIGINAL_PROTOCOL_SHA if name == "PROTOCOL.md" else h
        if digest((work / "r91" / name).read_bytes()) != expected:
            raise ValueError(f"{name} differs from the original frozen source")
    if with_raw:
        restore_raw(archives, save)


def smoke(work):
    with TemporaryDirectory(prefix="r91-mpl-") as mpl:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=mpl)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONOPTIMIZE", None)
        subprocess.run([sys.executable, "-B", "r91/run_r91.py", "--help"], cwd=work, env=env, check=True)
        code = (
            "import sys; sys.path.insert(0,'r91'); import run_r91 as r; "
            "record=r.frozen(); r.durable('frozen'); r.durable('lock'); r.durable('fit'); "
            "pre=r.load(r.D/'fixture-lock.json'); assert pre['qualified'] and pre['no_passive_control_actions']; "
            "assert pre['frozen_sha']==r.sha(r.D/'frozen.json') and pre['exact_R86_native_filter80_holds']==3200; "
            "assert record['expected_physics_count']==576 and record['expected_passive_channels']==3456; "
            "assert r.z.ARM=='filter80' and len(r.z.ARM_NAMES)==6; "
            "assert not (r.D/'R91-summary.json').exists(); "
            "print('R91 launcher, predecessor hashes, and archived fixture/test/fit locks verified; no runner stages executed.')"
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
            print(f"Verified {len(sources)} public R91 source and protocol files.")
            return
        if not args.archives or not args.workspace:
            raise ValueError("--archives and --workspace are required")
        target = args.workspace.resolve()
        if not target.parent.is_dir() or target.exists() or target == REPO or REPO in target.parents:
            raise ValueError("--workspace must be a new directory outside the clone with an existing parent")
        sys.dont_write_bytecode = True
        with TemporaryDirectory(prefix="r91-stage-", dir=target.parent) as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            restore(work, args.archives.resolve(), args.raw_audit, sources)
            if args.smoke:
                smoke(work)
            if target.exists():
                raise ValueError("--workspace already exists")
            work.rename(target)
        print(f"Restored owner-authorized R91 replay tree to {target} (no new experiment)")
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
        p.exit(1, f"R91 replay staging stopped: {error}\n")


if __name__ == "__main__":
    main()
