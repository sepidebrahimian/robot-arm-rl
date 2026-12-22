"""Verify or restore the original R87 archive context; never launch a study."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
COMPACT = "R87-results-and-replay.zip"
PROTOCOL = "R87-protocol-frozen.zip"
EDGE = "R87-execution-edge.zip"
RAW = ("R87-raw-routes-00-to-05.zip", "R87-raw-routes-06-to-11.zip")
RAW_INDEX = "R87-durable-archive-manifest.json"
HASHES = {
    COMPACT: "b8caf884ae2e37814d7cfd8f92fc962a6d5c63142d45005d75da611b50ea4c3f",
    PROTOCOL: "e88aced2b275e871ae9e4e51c7f132aae23539f48b25b21dcee45c8d38128780",
    EDGE: "6a5d1669c70bc1d7308e85419378c0c1cbac9818827fdc5a47c30acc176a9f61",
    RAW_INDEX: "e96656ff3efab47202b49efb49118995427b40898e649cf32e33e02b9d812162",
    RAW[0]: "2d2a9452decc8e78ba30df3e8df4704a79452b564977e2e0564239a81103826f",
    RAW[1]: "fa00e7b848f5cb43f92502ed55c4acf90f790a79593bda36c432efe74c423258",
}
R86_EVIDENCE = {
    "R86-summary.json": "daa30f049b1b1c3040bac39098bbbb683acffbb7be960b24bf8475d981a2d40c",
    "R86-audit.json": "c880cdb55cc9602025ebf7c968cf19240a0ddcfbd235198a1a06321d6063f1e6",
}


def digest(blob):
    return sha256(blob).hexdigest()


def verify_blob(name, blob):
    if digest(blob) != HASHES[name]:
        raise ValueError(f"{name} differs from the original archive")
    return blob


def check_source():
    sources = json.loads((HERE / "SOURCE-SHA256.json").read_text())
    expected = {"run_r87.py", "plant87.py", "analysis87.py", "run_checked_r87.py"}
    if set(sources) != expected:
        raise ValueError("Public source manifest does not describe the exact R87 source subset")
    for name, h in sources.items():
        if PurePosixPath(name).name != name:
            raise ValueError(f"Unsafe source path: {name}")
        blob = (HERE / name).read_bytes()
        if digest(blob) != h:
            raise ValueError(f"Public source differs from the archived bytes: {name}")
        compile(blob, name, "exec", dont_inherit=True)
    return sources


def r86_helper():
    spec = spec_from_file_location("r86_replay_stage", HERE.parent / "forward-r86" / "prepare_replay.py")
    helper = module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def restore_raw(archives, old, save):
    if any((archives / name).exists() for name in RAW):
        for name, first in zip(RAW, (0, 6), strict=True):
            expected = {f"raw/R87-test-block-{k:02d}.zip" for k in range(first, first + 6)}
            with old.open_mem(verify_blob(name, (archives / name).read_bytes())) as z:
                if set(z.namelist()) != expected or len(z.namelist()) != len(expected):
                    raise ValueError(f"Unexpected member list in {name}")
                for rel in sorted(expected):
                    save(rel.removeprefix("raw/"), z.read(rel))
        return
    sources = json.loads(verify_blob(RAW_INDEX, (archives / RAW_INDEX).read_bytes()))["raw_shards"]
    expected = {f"R87-test-block-{k:02d}.zip" for k in range(12)}
    if {source["name"] for source in sources} != expected or len(sources) != len(expected):
        raise ValueError("The original raw-shard index has an unexpected member list")
    raw_dir = archives / "raw-routes"
    if not raw_dir.is_dir():
        raw_dir = archives
    for source in sources:
        name = source["name"]
        blob = (raw_dir / name).read_bytes()
        if len(blob) != source["bytes"] or digest(blob) != source["sha256"]:
            raise ValueError(f"{name} differs from its original indexed bytes")
        save(name, blob)


def restore(work, archives, with_raw, sources):
    old = r86_helper()
    pack = lambda n: verify_blob(n, (archives / n).read_bytes())
    # R87 imports the original runtime, not the public-source preview.
    old.stage(work, archives, False, old.check_source())
    with old.open_mem(old.verify_blob(old.RESULTS, (archives / old.RESULTS).read_bytes())) as base:
        for name, h in R86_EVIDENCE.items():
            blob = base.read("run/" + name)
            if digest(blob) != h:
                raise ValueError(f"R86 dependency does not match R87's pinned {name}")
            old.write_once(work, "r86/run/" + name, blob)

    save = lambda rel, blob: old.write_once(work, "r87/" + rel, blob)
    with old.open_mem(pack(COMPACT)) as z:
        for name in (PROTOCOL, EDGE):
            blob = verify_blob(name, z.read(name))
            save(name, blob)
            with old.open_mem(blob) as nested:
                for rel in nested.namelist():
                    save(rel, nested.read(rel))
        for name in ("R87-preflight.zip", "R87-test-locked.zip", "R87-test-shared-fit.zip"):
            blob = z.read(name)
            save(name, blob)
            with old.open_mem(blob) as nested:
                for rel in nested.namelist():
                    if rel.startswith("raw/") and name == "R87-preflight.zip":
                        rel_out = rel.removeprefix("raw/")
                    elif rel.startswith("run/"):
                        rel_out = rel
                    else:
                        raise ValueError(f"Unexpected member {rel} in {name}")
                    save(rel_out, nested.read(rel))
        for name in ("fixture-lock.json", "test-lock.json", "durable-lock.json", "durable-fit.json", "test-fits.json"):
            save("run/" + name, z.read("run/" + name))
        save("report87.py", z.read("report87.py"))
    for name, expected in sources.items():
        if digest((work / "r87" / name).read_bytes()) != expected:
            raise ValueError(f"Restored {name} differs from its public source")
    if with_raw:
        restore_raw(archives, old, save)


def smoke(work):
    # Only import exactly restored source files; do not invoke any study stage.
    with TemporaryDirectory(prefix="r87-mpl-") as mpl:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=mpl)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONOPTIMIZE", None)
        subprocess.run([sys.executable, "-B", "r87/run_checked_r87.py", "--help"], cwd=work, env=env, check=True)
        code = (
            "import sys; sys.path.insert(0,'r87'); import run_checked_r87 as edge; "
            "r=edge.r; record=r.frozen(); r.durable('fit'); "
            "assert r.save is edge.archive_json and edge.plain(edge.np.int64(482)) == 482; "
            "assert record['expected_physics_role_count'] == 3072; "
            "assert not (r.D/'R87-summary.json').exists(); "
            "print('R87 original R86 evidence, archived fixture, checked launcher, and test/fit locks verified; no runner stages executed.')"
        )
        subprocess.run([sys.executable, "-B", "-c", code], cwd=work, env=env, check=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--check-source", action="store_true", help="Verify only the tracked source files")
    p.add_argument("--archives", type=Path, help="Local directory with owner-authorized unchanged archives")
    p.add_argument("--workspace", type=Path, help="New destination outside the Git clone")
    p.add_argument("--raw-audit", action="store_true", help="Restore already archived raw shards without computing their audit")
    p.add_argument("--smoke", action="store_true", help="Run launcher help and check original evidence/locks without scoring")
    args = p.parse_args()
    try:
        sources = check_source()
        if args.check_source:
            print(f"Verified and parsed {len(sources)} archived R87 source files.")
            return
        if not args.archives or not args.workspace:
            raise ValueError("--archives and --workspace are required")
        target = args.workspace.resolve()
        if not target.parent.is_dir() or target.exists() or target == REPO or REPO in target.parents:
            raise ValueError("--workspace must be a new directory outside the clone with an existing parent")
        # Executing the importer should not write anywhere in the Git clone.
        sys.dont_write_bytecode = True
        with TemporaryDirectory(prefix="r87-stage-", dir=target.parent) as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            restore(work, args.archives.resolve(), args.raw_audit, sources)
            if args.smoke:
                smoke(work)
            if target.exists():
                raise ValueError("--workspace already exists")
            work.rename(target)
        print(f"Restored owner-authorized R87 replay tree to {target} (no new experiment)")
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
        p.exit(1, f"R87 replay staging stopped: {error}\n")


if __name__ == "__main__":
    main()
