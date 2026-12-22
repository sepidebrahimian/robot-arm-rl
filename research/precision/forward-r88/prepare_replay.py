"""Verify R88 source or restore original local archives; never launch a study."""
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
COMPACT = "R88-results-and-replay.zip"
PROTOCOL = "R88-protocol-frozen.zip"
INDEX = "R88-durable-archive-manifest.json"
PREFLIGHT = "R88-preflight.zip"
LOCK = "R88-test-locked.zip"
FIT = "R88-test-shared-fit.zip"
HASHES = {
    COMPACT: "5d8854d733a543dbe11d3f6a0b5b3ae646341853bfeda845d7618b7d10e9019d",
    PROTOCOL: "d4e48967ce08c0d4f619943965fbb804ffdf9a5358cd236200d56b7c25428dc3",
    INDEX: "c503e52e42e06686d3b17a26b82c1e0b09bea8ce376329da0b96220afd2e9d59",
    PREFLIGHT: "02ca1f3b3c81a182d1f5a765d42e7e0bb5889a167a949f265ee67c4cf8e1db10",
    LOCK: "4644f7974d23915eaf2070e6c1ef3eed91d2cc28375c03ef422aa3515c46ed50",
    FIT: "9d4630d57bd478a62f866acd4fd77a122e6715b6a6536bdbca3e35d266e7cb1a",
}


def digest(blob):
    return sha256(blob).hexdigest()


def checked(name, blob):
    if digest(blob) != HASHES[name]:
        raise ValueError(f"{name} differs from the original archive")
    return blob


def check_source():
    sources = json.loads((HERE / "SOURCE-SHA256.json").read_text())
    if set(sources) != {"analysis88.py", "run_r88.py", "sensor88.py"}:
        raise ValueError("Unexpected public R88 source set")
    for name, h in sources.items():
        blob = (HERE / name).read_bytes()
        if digest(blob) != h:
            raise ValueError(f"{name} differs from the versioned archived source")
        compile(blob, name, "exec", dont_inherit=True)
    return sources


def restore_raw(archives, save):
    index = json.loads(checked(INDEX, (archives / INDEX).read_bytes()))
    if index["compact"]["sha256"] != HASHES[COMPACT]:
        raise ValueError("Raw manifest does not describe this compact archive")
    rows = index["raw_route_delay"]
    expected = {f"R88-test-block-{k:02d}.zip" for k in range(24)}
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


def restore(work, archives, with_raw, sources):
    spec = spec_from_file_location("r87_replay_stage", HERE.parent / "forward-r87" / "prepare_replay.py")
    r87 = module_from_spec(spec)
    spec.loader.exec_module(r87)
    # Follow the same checked prior dependency tree used for R87.
    r87.restore(work, archives, False, r87.check_source())
    old = r87.r86_helper()
    r87_pack = r87.verify_blob(r87.COMPACT, (archives / r87.COMPACT).read_bytes())
    old.write_once(work, "r87/" + r87.COMPACT, r87_pack)
    save = lambda rel, blob: old.write_once(work, "r88/" + rel, blob)
    with old.open_mem(checked(COMPACT, (archives / COMPACT).read_bytes())) as z:
        for name in (PROTOCOL, PREFLIGHT, LOCK, FIT):
            blob = checked(name, z.read(name))
            save(name, blob)
            with old.open_mem(blob) as nested:
                for rel in nested.namelist():
                    if name == PROTOCOL or rel.startswith("run/"):
                        save(rel, nested.read(rel))
                    elif name == PREFLIGHT and rel == "raw/R88-fixture-block-00.zip":
                        save(rel.removeprefix("raw/"), nested.read(rel))
                    else:
                        raise ValueError(f"Unexpected member {rel} in {name}")
        for name in (
            "run/fixture-lock.json", "run/fixture-fits.json", "run/test-lock.json",
            "run/test-fits.json", "run/durable-lock.json", "run/durable-fit.json", "report88.py",
        ):
            save(name, z.read(name))
    for name, h in sources.items():
        if digest((work / "r88" / name).read_bytes()) != h:
            raise ValueError(f"{name} differs from the public archived source")
    if with_raw:
        restore_raw(archives, save)


def smoke(work):
    with TemporaryDirectory(prefix="r88-mpl-") as mpl:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=mpl)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONOPTIMIZE", None)
        subprocess.run([sys.executable, "-B", "r88/run_r88.py", "--help"], cwd=work, env=env, check=True)
        code = (
            "import sys; sys.path.insert(0,'r88'); import run_r88 as r; "
            "record=r.frozen(); r.durable('lock'); r.durable('fit'); "
            "pre=r.load(r.D/'fixture-lock.json'); assert pre['qualified']; "
            "assert record['expected_physics_role_count'] == 4608; "
            "assert tuple(r.z.SENSORS) == ('native','qdirect','qder'); "
            "assert not (r.D/'R88-summary.json').exists(); "
            "print('R88 launcher, predecessor hashes, and archived fixture/test/fit locks verified; no runner stages executed.')"
        )
        subprocess.run([sys.executable, "-B", "-c", code], cwd=work, env=env, check=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--check-source", action="store_true", help="Verify only the tracked source")
    p.add_argument("--archives", type=Path, help="Local directory with owner-authorized unchanged archives")
    p.add_argument("--workspace", type=Path, help="New destination outside the Git clone")
    p.add_argument("--raw-audit", action="store_true", help="Stage existing raw route/delay files without auditing")
    p.add_argument("--smoke", action="store_true", help="Load the checked entry point and verify original locks")
    args = p.parse_args()
    try:
        sources = check_source()
        if args.check_source:
            print(f"Verified and parsed {len(sources)} archived R88 source files.")
            return
        if not args.archives or not args.workspace:
            raise ValueError("--archives and --workspace are required")
        target = args.workspace.resolve()
        if not target.parent.is_dir() or target.exists() or target == REPO or REPO in target.parents:
            raise ValueError("--workspace must be a new directory outside the clone with an existing parent")
        sys.dont_write_bytecode = True
        with TemporaryDirectory(prefix="r88-stage-", dir=target.parent) as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            restore(work, args.archives.resolve(), args.raw_audit, sources)
            if args.smoke:
                smoke(work)
            if target.exists():
                raise ValueError("--workspace already exists")
            work.rename(target)
        print(f"Restored owner-authorized R88 replay tree to {target} (no new experiment)")
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
        p.exit(1, f"R88 replay staging stopped: {error}\n")


if __name__ == "__main__":
    main()
