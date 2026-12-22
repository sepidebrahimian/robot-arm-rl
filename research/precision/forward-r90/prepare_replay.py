"""Verify R90 source or restore original local archives; never launch a study."""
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
COMPACT = "R90-results-and-replay.zip"
PROTOCOL = "R90-protocol-frozen.zip"
INDEX = "R90-durable-archive-manifest.json"
PREFLIGHT = "R90-preflight.zip"
LOCK = "R90-test-locked.zip"
FIT = "R90-test-shared-fit.zip"
HASHES = {
    COMPACT: "75060bac2bfbce238f6e2f32f874d422e0a9376b07fdd69b4bc9ba2e5d05d67b",
    PROTOCOL: "43ce167ca89a83d8a4af2ae3ea15ff2bbf81ed20ea8e34e931c63c71091b392a",
    INDEX: "9bd8d3bce7c5258789ba36134322bde0e40668691fcc3a083b5a46d0a321a2ea",
    PREFLIGHT: "c615365add76dc1fb36297cc41e71bb0cf2e5409b114cb077b54b5b84abd3190",
    LOCK: "db28d1f48e0bede701c69a8eae00e9c514f5a83b13c0ee10e7170fed3f447e73",
    FIT: "a041f705aa2b8f2d6398d2d60c822b561c8908339daf123c848ddadfa97af66f",
}


def digest(blob):
    return sha256(blob).hexdigest()


def checked(name, blob):
    if digest(blob) != HASHES[name]:
        raise ValueError(f"{name} differs from the original archive")
    return blob


def check_source():
    sources = json.loads((HERE / "SOURCE-SHA256.json").read_text())
    if set(sources) != {"analysis90.py", "run_r90.py", "passive90.py"}:
        raise ValueError("Unexpected public R90 source set")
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
    expected = {f"R90-test-block-{k:02d}.zip" for k in range(12)}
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
    def helper(name):
        spec = spec_from_file_location(name + "_replay", HERE.parent / ("forward-" + name) / "prepare_replay.py")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    r89 = helper("r89")
    old = helper("r86")
    # Keep the exact prior compact archives; R90 verifies their lineage.
    r89.restore(work, archives, False, r89.check_source())
    r89_pack = r89.checked(r89.COMPACT, (archives / r89.COMPACT).read_bytes())
    old.write_once(work, "r89/" + r89.COMPACT, r89_pack)
    save = lambda rel, blob: old.write_once(work, "r90/" + rel, blob)
    with old.open_mem(checked(COMPACT, (archives / COMPACT).read_bytes())) as z:
        for name in (PROTOCOL, PREFLIGHT, LOCK, FIT):
            blob = checked(name, z.read(name))
            save(name, blob)
            with old.open_mem(blob) as nested:
                for rel in nested.namelist():
                    if name == PROTOCOL or rel.startswith("run/"):
                        save(rel, nested.read(rel))
                    elif name == PREFLIGHT and rel == "raw/R90-fixture-block-00.zip":
                        save(rel.removeprefix("raw/"), nested.read(rel))
                    else:
                        raise ValueError(f"Unexpected member {rel} in {name}")
        for name in (
            "run/fixture-lock.json", "run/fixture-fits.json", "run/test-lock.json",
            "run/test-fits.json", "run/durable-frozen.json", "run/durable-lock.json",
            "run/durable-fit.json", "report90.py",
        ):
            save(name, z.read(name))
    for name, h in sources.items():
        if digest((work / "r90" / name).read_bytes()) != h:
            raise ValueError(f"{name} differs from the public archived source")
    if with_raw:
        restore_raw(archives, save)


def smoke(work):
    with TemporaryDirectory(prefix="r90-mpl-") as mpl:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=mpl)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONOPTIMIZE", None)
        subprocess.run([sys.executable, "-B", "r90/run_r90.py", "--help"], cwd=work, env=env, check=True)
        code = (
            "import sys; sys.path.insert(0,'r90'); import run_r90 as r; "
            "record=r.frozen(); r.durable('frozen'); r.durable('lock'); r.durable('fit'); "
            "pre=r.load(r.D/'fixture-lock.json'); assert pre['qualified']; "
            "assert record['expected_physics_count'] == 384 and record['expected_passive_variants'] == 3072; "
            "assert r.z.ARM == 'filter80' and len(r.z.CODES) == 8; "
            "assert not (r.D/'R90-summary.json').exists(); "
            "print('R90 launcher, predecessor hashes, and archived fixture/test/fit locks verified; no runner stages executed.')"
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
            print(f"Verified and parsed {len(sources)} archived R90 source files.")
            return
        if not args.archives or not args.workspace:
            raise ValueError("--archives and --workspace are required")
        target = args.workspace.resolve()
        if not target.parent.is_dir() or target.exists() or target == REPO or REPO in target.parents:
            raise ValueError("--workspace must be a new directory outside the clone with an existing parent")
        sys.dont_write_bytecode = True
        with TemporaryDirectory(prefix="r90-stage-", dir=target.parent) as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            restore(work, args.archives.resolve(), args.raw_audit, sources)
            if args.smoke:
                smoke(work)
            if target.exists():
                raise ValueError("--workspace already exists")
            work.rename(target)
        print(f"Restored owner-authorized R90 replay tree to {target} (no new experiment)")
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
        p.exit(1, f"R90 replay staging stopped: {error}\n")


if __name__ == "__main__":
    main()
