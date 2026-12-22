"""Verify or stage the owned R86 replay archives without starting a study."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULTS = "R86-results-and-replay.zip"
PROTOCOL = "R86-protocol-frozen.zip"
RUNTIME = "R86-runtime-pinned.zip"
R85 = "R85-complete-audited.zip"
R82 = "R82-execution-edge-v3.zip"
RAW = ("R86-raw-routes-00-to-05.zip", "R86-raw-routes-06-to-11.zip")
HASHES = {
    RESULTS: "9f904fbc409ef04fd7e1e4f6c74732fd3c2749b37682f34b98ae29d368c0935d",
    PROTOCOL: "5c7d2218962b090d596a485f239637b23e519953f15b32d1b5572eb12706792a",
    RUNTIME: "53dae277d99581859cdffbfab8ffceb0e7bf5f57cbb2a36674f6aefe1658828f",
    R85: "f485659929557f175f4b479b4f4b976607b0c202ed90ac4d2c35a4ad7c186f68",
    R82: "45102abc4e37ec579f535fd1565b05c0689b18d4d917d29bd3c8a8e1185a5ceb",
    RAW[0]: "6205bcdfc344a7fdd8160b5a312a633f396a5f79b2add8c07befa4e414e06eeb",
    RAW[1]: "1428610d9c35a99d05d797363ca34dc5455e422236ace1a1dc062b4e747ffdba",
}
RUN_JSON = (
    "frozen.json", "fixture-lock.json", "test-lock.json",
    "lock-durable-receipt.json", "fit-durable-receipt.json", "test-fits.json",
)


def digest(blob):
    return sha256(blob).hexdigest()


def verify_blob(name, blob):
    if digest(blob) != HASHES[name]:
        raise ValueError(f"{name} differs from the original archive")
    return blob


def check_source():
    sources = json.loads((HERE / "SOURCE-SHA256.json").read_text())
    for name, h in sources.items():
        relative = PurePosixPath(name)
        if relative.name != name:
            raise ValueError(f"Bad source name: {name}")
        blob = (HERE / name).read_bytes()
        if digest(blob) != h:
            raise ValueError(f"Source differs from recorded archived bytes: {name}")
        if name.endswith(".py"):
            compile(blob, name, "exec", dont_inherit=True)
    return sources


def write_once(work, rel, blob):
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts or "\\" in rel or not p.name:
        raise ValueError(f"Unsafe archive member: {rel}")
    target = work.joinpath(*p.parts)
    if target.exists():
        if target.read_bytes() != blob:
            raise ValueError(f"Conflicting checked bytes at {rel}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(blob)


def open_mem(blob):
    return ZipFile(BytesIO(blob))


def copy_group(work, archive, raw_name, raw_members):
    with open_mem(verify_blob(raw_name, (archive / raw_name).read_bytes())) as z:
        if set(z.namelist()) != {"raw/" + n for n in raw_members}:
            raise ValueError(f"Unexpected members in {raw_name}")
        for n in raw_members:
            write_once(work, "r86/" + n, z.read("raw/" + n))


def stage(work, archives, raw_audit, sources):
    pack = lambda k: verify_blob(k, (archives / k).read_bytes())
    # Own R86 pack holds its original code, fit and lock bytes, and exact
    # historical source lineage. It is not replaced by a newly generated lock.
    with open_mem(pack(RESULTS)) as z:
        prot = verify_blob(PROTOCOL, z.read(PROTOCOL))
        base = verify_blob(RUNTIME, z.read(RUNTIME))
        write_once(work, "r86/" + PROTOCOL, prot)
        write_once(work, "r86/" + RUNTIME, base)
        with open_mem(prot) as p:
            for n in p.namelist():
                write_once(work, "r86/" + n, p.read(n))
        with open_mem(base) as b:
            for n in b.namelist():
                if not n.startswith("work/"):
                    raise ValueError(f"Unexpected runtime member: {n}")
                write_once(work, n.removeprefix("work/"), b.read(n))
        for n in ("R86-test-locked.zip", "R86-test-shared-fit.zip", "report86.py"):
            write_once(work, "r86/" + n, z.read(n))
        for n in RUN_JSON:
            write_once(work, "r86/run/" + n, z.read("run/" + n))
    # Preserve the original import and scoped fixture/QA overlays.
    edge = pack(R82)
    write_once(work, "r82/" + R82, edge)
    with open_mem(edge) as z:
        for n in z.namelist():
            blob = z.read(n)
            write_once(work, "r82/" + n, blob)
            if n.endswith(".zip"):
                with open_mem(blob) as patch:
                    for m in patch.namelist():
                        if m.endswith((".py", ".json")):
                            write_once(work, "r82/" + m, patch.read(m))
    # The complete older archive is an integrity anchor, not a R86 outcome.
    recovered = pack(R85)
    write_once(work, "r85/" + R85, recovered)
    with open_mem(recovered) as z:
        with open_mem(z.read("main/R85-results-replay-index.zip")) as core:
            for n in ("R85-protocol-frozen.zip", "R85-unopened-independent-manifest.json"):
                blob = core.read(n)
                write_once(work, "r85/" + n, blob)
                if n.endswith(".zip"):
                    with open_mem(blob) as frozen:
                        for m in frozen.namelist():
                            if m.startswith("work/r85/run/"):
                                write_once(work, m.removeprefix("work/"), frozen.read(m))
        blob = z.read("recovery/R85-preflight.zip")
        write_once(work, "r85/R85-preflight.zip", blob)
        with open_mem(blob) as fixture:
            write_once(work, "r85/run/fixture-fits.json", fixture.read("run/fixture-fits.json"))
            for k in (0, 1):
                n = f"R85-fixture-block-{k:02d}.zip"
                write_once(work, "r85/" + n, fixture.read("raw/" + n))
    for n, h in sources.items():
        if digest((work / "r86" / n).read_bytes()) != h:
            raise ValueError(f"Staged code differs from versioned source: {n}")
    if raw_audit:
        for key, start in zip(RAW, (0, 6), strict=True):
            copy_group(work, archives, key, [f"R86-test-block-{k:02d}.zip" for k in range(start, start + 6)])


def smoke(work):
    # This is called only on the fresh tree staged from the exact top-level
    # SHA-256 anchors. Do not execute Python out of arbitrary other workspaces.
    # No fixture, fit, score or audit stage is called.
    with TemporaryDirectory(prefix="r86-mpl-") as config:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=config)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONOPTIMIZE", None)
        subprocess.run([sys.executable, "-B", "r86/run_r86.py", "--help"], cwd=work, env=env, check=True)
        code = (
            "import sys; sys.path.insert(0,'r86'); "
            "import run_r86 as r; import launch_r82; "
            "r.exact_assets(); data=r.frozen(); r.fixture_lock(); r.effective_test(); "
            "assert launch_r82.legacy is launch_r82.runner.b.r50; "
            "assert not (r.D/'R86-summary.json').exists(); "
            "print(f'R86 original launch alias and {len(data[\"runtime_python_enabled\"])} runtime hashes verified; "
            "fixture/holdout/fit locks checked without scoring.')"
        )
        subprocess.run([sys.executable, "-B", "-c", code], cwd=work, env=env, check=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check-source", action="store_true", help="Verify and parse the Git source files only")
    parser.add_argument("--archives", type=Path, help="Local directory with owner-authorized exact packages")
    parser.add_argument("--workspace", type=Path, help="New directory for the original work tree")
    parser.add_argument("--raw-audit", action="store_true", help="Stage existing archived route blocks without running the audit")
    parser.add_argument("--smoke", action="store_true", help="Load the checked entry point and verify its original locks")
    args = parser.parse_args()
    try:
        sources = check_source()
        if args.check_source:
            print(f"Verified and parsed {len(sources)} archived source/dependency files.")
            return
        if not args.archives or not args.workspace:
            raise ValueError("--archives and --workspace are required")
        target = args.workspace.resolve()
        if not target.parent.is_dir() or target.exists() or target == REPO or REPO in target.parents:
            raise ValueError("--workspace must be a new directory outside the clone with an existing parent")
        with TemporaryDirectory(prefix="r86-stage-", dir=target.parent) as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            stage(work, args.archives.resolve(), args.raw_audit, sources)
            if args.smoke:
                smoke(work)
            if target.exists():
                raise ValueError("--workspace already exists")
            work.rename(target)
        print(f"Restored private R86 work tree to {target} (no new experiment)")
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
        parser.exit(1, f"R86 replay staging stopped: {error}\n")


if __name__ == "__main__":
    main()
