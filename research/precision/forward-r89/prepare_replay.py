"""Verify R89 source or restore original local archives; never launch a study."""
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
COMPACT = "R89-results-and-replay.zip"
PROTOCOL = "R89-protocol-frozen.zip"
INDEX = "R89-durable-archive-manifest.json"
PREFLIGHT = "R89-preflight.zip"
LOCK = "R89-test-locked.zip"
FIT = "R89-test-shared-fit.zip"
HASHES = {
    COMPACT: "fdc7547dad6340ae1f1de369d497f67e80353ec4792069416dce5bc6d51a457e",
    PROTOCOL: "04ffe897016b073aa927134d77ccf5167e0fd8a2e19cd924176ed321a0d246d6",
    INDEX: "849a2125d970ccb08d5bc90b18c325d0ce40c399b9ac9afc9643fd6aeb1560ae",
    PREFLIGHT: "14fd7bfd0a6fe4277ce9eed14103c901b48982600ac539b17857d667a0fbf872",
    LOCK: "3a17b6685407189025bf797abc9a3f0c5afa92022b26ecc6dc795fd958e85c76",
    FIT: "8333c17fba5b3b6c94246c7d5de04b4aef21a64e6c88575951c7987ce7cab9a0",
}


def digest(blob):
    return sha256(blob).hexdigest()


def checked(name, blob):
    if digest(blob) != HASHES[name]:
        raise ValueError(f"{name} differs from the original archive")
    return blob


def check_source():
    sources = json.loads((HERE / "SOURCE-SHA256.json").read_text())
    if set(sources) != {"analysis89.py", "run_r89.py", "plant89.py"}:
        raise ValueError("Unexpected public R89 source set")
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
    expected = {f"R89-test-block-{k:02d}.zip" for k in range(12)}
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

    r88 = helper("r88")
    old = helper("r86")
    # Keep the exact original R88 sensor and every required predecessor hash.
    r88.restore(work, archives, False, r88.check_source())
    r88_pack = r88.checked(r88.COMPACT, (archives / r88.COMPACT).read_bytes())
    old.write_once(work, "r88/" + r88.COMPACT, r88_pack)
    save = lambda rel, blob: old.write_once(work, "r89/" + rel, blob)
    with old.open_mem(checked(COMPACT, (archives / COMPACT).read_bytes())) as z:
        for name in (PROTOCOL, PREFLIGHT, LOCK, FIT):
            blob = checked(name, z.read(name))
            save(name, blob)
            with old.open_mem(blob) as nested:
                for rel in nested.namelist():
                    if name == PROTOCOL or rel.startswith("run/"):
                        save(rel, nested.read(rel))
                    elif name == PREFLIGHT and rel == "raw/R89-fixture-block-00.zip":
                        save(rel.removeprefix("raw/"), nested.read(rel))
                    else:
                        raise ValueError(f"Unexpected member {rel} in {name}")
        for name in (
            "run/fixture-lock.json", "run/fixture-fits.json", "run/test-lock.json",
            "run/test-fits.json", "run/durable-lock.json", "run/durable-fit.json", "report89.py",
        ):
            save(name, z.read(name))
    for name, h in sources.items():
        if digest((work / "r89" / name).read_bytes()) != h:
            raise ValueError(f"{name} differs from the public archived source")
    if with_raw:
        restore_raw(archives, save)


def smoke(work):
    with TemporaryDirectory(prefix="r89-mpl-") as mpl:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=mpl)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONOPTIMIZE", None)
        subprocess.run([sys.executable, "-B", "r89/run_r89.py", "--help"], cwd=work, env=env, check=True)
        code = (
            "import sys; sys.path.insert(0,'r89'); import run_r89 as r; "
            "record=r.frozen(); r.durable('lock'); r.durable('fit'); "
            "pre=r.load(r.D/'fixture-lock.json'); assert pre['qualified']; "
            "assert record['expected_physics_role_count'] == 3072; "
            "assert tuple(r.z.GSET) == ('original_gain','stronger_gain'); "
            "assert not (r.D/'R89-summary.json').exists(); "
            "print('R89 launcher, predecessor hashes, and archived fixture/test/fit locks verified; no runner stages executed.')"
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
            print(f"Verified and parsed {len(sources)} archived R89 source files.")
            return
        if not args.archives or not args.workspace:
            raise ValueError("--archives and --workspace are required")
        target = args.workspace.resolve()
        if not target.parent.is_dir() or target.exists() or target == REPO or REPO in target.parents:
            raise ValueError("--workspace must be a new directory outside the clone with an existing parent")
        sys.dont_write_bytecode = True
        with TemporaryDirectory(prefix="r89-stage-", dir=target.parent) as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            restore(work, args.archives.resolve(), args.raw_audit, sources)
            if args.smoke:
                smoke(work)
            if target.exists():
                raise ValueError("--workspace already exists")
            work.rename(target)
        print(f"Restored owner-authorized R89 replay tree to {target} (no new experiment)")
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
        p.exit(1, f"R89 replay staging stopped: {error}\n")


if __name__ == "__main__":
    main()
