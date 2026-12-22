"""Verify R95 source and restore original local archives; no runner stages are executed."""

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
COMPACT = "R95-results-and-replay.zip"
INDEX = "R95-durable-archive-manifest.json"
PROTOCOL = "R95-protocol-frozen.zip"
ROUTES = "run/R95-raw-route-index.json"
METRICS = "R95-audited-metrics-index.json"
PINS = {
    COMPACT: "8ba83a860060316a01f7a0c7e0956cc0c366ecc0d6c2e7c1d61c0ea5db0ca00c",
    INDEX: "22000c1b926cb56472fde829ea100560a2e949e4b6f8b1b5331b8369fd17aae5",
    PROTOCOL: "ea63ffbbc4fa5e4e11bafbdc2ba8cdc0ac5393efb63c5b869c873e673f4f0cd2",
}
# The public reading copies omit private selection values. Never run these
# copies as if they were the archived originals.
EDITED = {"policy95.py", "run_r95.py", "PROTOCOL.md"}
SOURCE = EDITED | {"analysis95.py", "REPLAY.md"}
ARCHIVES = {
    "frozen": PROTOCOL,
    "lock": "R95-qualification-locked.zip",
    "preflight": "R95-preflight.zip",
    "dev-fit": "R95-development-fits.zip",
    "selection": "R95-dose-selection.zip",
    "test-fit": "R95-qualification-fits.zip",
}
OUTCOMES = ("R95-summary.json", "R95-audit.json", "R95-episode-results.jsonl")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(blob):
    return sha256(blob).hexdigest()


def checked(name, blob):
    require(digest(blob) == PINS[name], f"{name} differs from the original archive")
    return blob


def check_source():
    sources = json.loads((HERE / "SOURCE-SHA256.json").read_text())
    require(set(sources) == SOURCE, "Unexpected set of public R95 source files")
    for name, h in sources.items():
        blob = (HERE / name).read_bytes()
        require(digest(blob) == h, f"{name} differs from the versioned public source")
        if name.endswith(".py"):
            compile(blob, name, "exec", dont_inherit=True)
    return sources


def helper(name):
    file = HERE.parent / f"forward-{name}" / "prepare_replay.py"
    spec = spec_from_file_location(name + "_replay", file)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(path):
    return json.loads(path.read_bytes())


def check_bytes(blob, row, name):
    require(len(blob) == row["bytes"] and digest(blob) == row["sha256"],
            f"{name} differs from the original indexed bytes")
    return blob


def transfer(archives, row, rel, evidence):
    require(row["file"] == rel and row["verified_drive_sha256"] == evidence["sha256"]
            and row["bytes"] == evidence["bytes"] < 10_000_000, "Transfer manifest mismatch")
    return check_bytes((archives / rel).read_bytes(), evidence, rel)


def restore_predecessor(work, archives, old):
    r94 = helper("r94")
    # Retain exact R94 ancestry and the five existing actors. R94 raw routes
    # and validation transfer shards are not R95 inputs.
    r94.restore(work, archives, False, r94.check_source())
    stage = work / "r94"
    compact = r94.checked(r94.COMPACT, (archives / r94.COMPACT).read_bytes())
    original_index = r94.checked(r94.INDEX, (archives / r94.INDEX).read_bytes())
    index = json.loads(original_index)
    old.write_once(work, "r94/" + r94.COMPACT, compact)
    old.write_once(work, "r94/" + r94.INDEX, original_index)

    def save(rel, blob):
        old.write_once(work, "r94/" + rel, blob)

    with old.open_mem(compact) as z:
        r94.stage_checkpoints(stage, archives, index, z, index["compact_members"], save, old.open_mem)


def stage_development(stage, archives, index, open_mem, save):
    manifest = index["development_dose_only"]
    selection = load(stage / "run/dose-selection.json")
    frozen_bytes = (stage / "run/frozen.json").read_bytes()
    frozen = json.loads(frozen_bytes)
    roles = frozen["development_fixed_roles"]
    receipts = selection["development_receipts"]
    fit_sha = digest((stage / "run/dev-fits.json").read_bytes())
    lock_sha = digest((stage / "run/qualification-lock.json").read_bytes())
    require(len(manifest) == len(receipts) == len(roles) == 46 and selection["test_fit_not_yet_accessed"]
            and selection["frozen_sha"] == digest(frozen_bytes) and selection["qualification_prelock_sha"] == lock_sha,
            "Development selection provenance mismatch")
    for i, (row, receipt, role) in enumerate(zip(manifest, receipts, roles, strict=True)):
        name = f"R95-dev-config-{i:02d}.zip"
        file = f"dev/{name}"
        require(row["index"] == i and receipt["name"] == name and row["library_id"] == receipt["library_id"]
                and receipt["frozen_sha"] == selection["frozen_sha"]
                and receipt == load(stage / f"run/dev-{i:02d}-durable.json"),
                "Development receipt differs from the locked selection")
        blob = transfer(archives, row, file, receipt)
        with open_mem(blob) as z:
            require(z.namelist() == ["metadata.json"] and z.testzip() is None, f"{name} is not the original readable configuration")
            meta = json.loads(z.read("metadata.json"))
            require(meta["index"] == i and meta["role"] == role and len(meta["rows"]) == 336
                    and meta["frozen_sha"] == selection["frozen_sha"] and meta["dev_fit_sha"] == fit_sha,
                    f"{name} does not match the fixed development record")
        save(file, blob)
    return len(manifest)


def stage_routes(stage, archives, index, open_mem, save):
    raw = load(stage / ROUTES)
    blocks = index["qualification_route_delay_blocks"]
    routes = raw["route_delay_blocks"]
    roles = load(stage / "run/frozen.json")["raw_case_matched_roles"]
    actual_hashes = {k: digest((stage / "run" / k).read_bytes()) for k in (
        "frozen.json", "qualification-lock.json", "dose-selection.json", "test-fits.json")}
    require(len(roles) == 19 and len(routes) == len(blocks) == 36 and raw["hashes"] == actual_hashes,
            "Wrong route index or qualification/fit/scalar ancestry")
    total = trials = 0
    for i, (block, route) in enumerate(zip(blocks, routes, strict=True)):
        parts = block["individually_readable_parts"]
        refs = route["parts"]
        require(block["index"] == route["block"] == i and block["rows"] == route["rows"] == 532
                and route["version"] == actual_hashes and route["roles"] == roles and len(parts) == len(refs) == 3,
                "Qualification route/role index mismatch")
        captured = []
        for j, (row, ref) in enumerate(zip(parts, refs, strict=True), 1):
            name = f"R95-test-block-{i:02d}-{j}.zip"
            file = f"raw/{name}"
            require(ref["name"] == name and row["rows"] == ref["rows"] == ref["number_of_cases"] * 19
                    and row["number_of_cases"] == ref["number_of_cases"], "Unexpected qualification part design")
            blob = transfer(archives, row, file, ref)
            with open_mem(blob) as z:
                require(z.namelist() == ["metadata.json", "traces.npz"] and z.testzip() is None,
                        f"{name} is not an independently readable trace archive")
                meta = json.loads(z.read("metadata.json"))
            case_id = meta["case_ids"]
            expected = [(c, k) for c in case_id for k in roles]
            require(meta["block"] == i and meta["part"] == str(j) and meta["versions"] == actual_hashes
                    and meta["source_roles"] == roles and len(case_id) == ref["number_of_cases"]
                    and [(r["case_id"], r["arm"]) for r in meta["rows"]] == expected,
                    f"{name} does not contain its exact matched route/role metadata")
            captured.extend(case_id)
            save(file, blob)
            total += 1
            trials += ref["rows"]
        require(len(captured) == len(set(captured)) == 28, "Duplicate or missing case within one route")
    require(total == raw["number_of_transfer_parts"] == 108 and trials == raw["physical_rows"] == 19152,
            "Incomplete qualification transfer")
    return total


def stage_metrics(stage, archives, index, open_mem):
    metrics = load(stage / METRICS)
    rows = index["audited_metrics_lossless_parts"]
    refs = metrics["archives"]
    require(len(rows) == len(refs) == 12 and metrics["accurate_scoring_retained"], "Unexpected archived-metrics index")
    private = stage / "archived-evidence"
    private.mkdir()
    total = 0
    h = sha256()
    # Do not place precomputed outcomes in run/; an independently authorized
    # archive audit can write there without replacing original evidence.
    with (private / "R95-episode-results.jsonl").open("xb") as target:
        for i, (row, ref) in enumerate(zip(rows, refs, strict=True)):
            name = f"R95-audited-metrics-{i:02d}.zip"
            payload = f"qualification-metrics-{i:02d}.jsonl"
            require(ref["name"] == row["file"] == name and ref["payload_name"] == payload
                    and all(row[k] == ref[k] for k in ("payload_name", "payload_sha256", "rows")),
                    "Archived-metrics shard provenance mismatch")
            require(row["verified_drive_sha256"] == ref["sha256"] and row["bytes"] == ref["bytes"],
                    "Archived-metrics transfer checksum mismatch")
            blob = check_bytes((archives / "metrics" / name).read_bytes(), ref, name)
            with open_mem(blob) as z:
                require(z.namelist() == [payload] and z.testzip() is None, f"{name} is not the original readable metrics archive")
                data = z.read(payload)
            require(digest(data) == row["payload_sha256"] and data.endswith(b"\n") and data.count(b"\n") == row["rows"],
                    "Archived-metrics shard payload mismatch")
            target.write(data)
            h.update(data)
            total += row["rows"]
    prior = index["scientific_and_reader_replay"]["exact_rc"]["R95-episode-results.jsonl"]
    require(total == metrics["total_rows"] == 19152 and h.hexdigest() == metrics["original_rows_sha256"] == prior,
            "Recombined archived-metrics bytes differ")
    return len(refs)


def restore(work, archives, with_raw, sources):
    old = helper("r86")
    restore_predecessor(work, archives, old)
    compact = checked(COMPACT, (archives / COMPACT).read_bytes())
    index = json.loads(checked(INDEX, (archives / INDEX).read_bytes()))
    members = index["compact_members"]
    require(index["exact_compact"]["verified_drive_sha256"] == PINS[COMPACT]
            and index["exact_compact"]["bytes"] == len(compact)
            and index["terminal_R95"] and index["no_R96"] and index["no_training"] and index["no_promotion"],
            "Final manifest does not describe the original closed R95 archive")

    def save(rel, blob):
        old.write_once(work, "r95/" + rel, blob)

    stage = work / "r95"
    with old.open_mem(compact) as z:
        require(set(z.namelist()) == set(members) and len(z.namelist()) == len(members), "Compact manifest mismatch")

        def read(name):
            return check_bytes(z.read(name), members[name], name)

        for kind, name in ARCHIVES.items():
            blob = read(name)
            if name == PROTOCOL:
                checked(PROTOCOL, blob)
            save(name, blob)
            with old.open_mem(blob) as nested:
                for rel in nested.namelist():
                    require(name == PROTOCOL or rel.startswith("run/"), f"Unexpected member in {name}")
                    save(rel, nested.read(rel))
            key = f"run/durable-{kind}.json"
            save(key, read(key))
        original = load(stage / "run/frozen.json")
        require(index["exact_R94_frozen_dependency"] == original["exact_r94_owners_artifacts"],
                "R94 lineage differs from the locked experiment")
        require(all(digest((work / "r94" / name).read_bytes()) == h
                    for name, h in original["exact_r94_owners_artifacts"].items()),
                "R94 public-source restore did not recover exact ancestor bytes")
        for name, h in sources.items():
            exact = read(name)
            require((stage / name).read_bytes() == exact and digest(exact) == original["file_hashes"][name]
                    and (name in EDITED or digest(exact) == h), f"{name} differs from the archived frozen source")
        if with_raw:
            for name in (ROUTES, METRICS, *(f"run/dev-{i:02d}-durable.json" for i in range(46))):
                save(name, read(name))
    require(not any((stage / "run" / n).exists() for n in OUTCOMES), "Precomputed qualification outcomes should not be placed in run/")
    if not with_raw:
        return None
    dev = stage_development(stage, archives, index, old.open_mem, save)
    routes = stage_routes(stage, archives, index, old.open_mem, save)
    metrics = stage_metrics(stage, archives, index, old.open_mem)
    return dev, routes, metrics


def smoke(work, with_raw):
    with TemporaryDirectory(prefix="r95-mpl-") as mpl:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=mpl, TMPDIR=mpl)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONOPTIMIZE", None)
        subprocess.run([sys.executable, "-B", "r95/run_r95.py", "--help"], cwd=work, env=env, check=True)
        code = (
            "import sys; sys.path.insert(0,'r95'); import run_r95 as r; "
            "record=r.frozen(); r.durable('test-fit'); pre=r.load(r.D/'preflight.json'); "
            "assert pre['preflight_passed'] and pre['no_training'] and pre['counts']['forcezero_exact_native_holds']==8000; "
            "assert pre['counts']['forceone_exact_original_actor_holds']==8000; "
            "assert record['no_R96'] and len(record['ancestral_R94_checkpoint_map'])==5; "
            "assert record['expected_test_runs']==19152 and record['expected_development_runs']==15456; "
            "assert len(r.p.DEV_ROLES)==46 and len(r.p.ROLES)==19; "
            "assert not (r.D/'R95-summary.json').exists(); "
        )
        if with_raw:
            code += (
                "assert len([r.dev_durable(i) for i in range(46)])==46; "
                "assert len(list(r.R.glob('R95-test-block-*.zip')))==108; "
            )
        code += "print('Verified original R95 CLI and owner archive provenance. No training, audit, or other runner stage was called.')"
        subprocess.run([sys.executable, "-B", "-c", code], cwd=work, env=env, check=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--check-source", action="store_true", help="Check public source and protocol without owner archives")
    p.add_argument("--archives", type=Path, help="Local directory with owner-authorized unchanged archives")
    p.add_argument("--workspace", type=Path, help="New directory outside the clone for the private restore")
    p.add_argument("--raw-audit", action="store_true", help="Stage existing development, raw and metrics archives without scoring")
    p.add_argument("--smoke", action="store_true", help="Verify original CLI, parent archives, checkpoints and locks")
    args = p.parse_args()
    try:
        require(not sys.flags.optimize, "Do not use python -O; pinned archive checks require assertions")
        sources = check_source()
        if args.check_source:
            print(f"Verified {len(sources)} public R95 source and protocol files.")
            return
        require(args.archives and args.workspace, "--archives and --workspace are required")
        target = args.workspace.resolve()
        require(target.parent.is_dir() and not target.exists() and target != REPO and REPO not in target.parents,
                "--workspace must be a new directory outside the clone with an existing parent")
        sys.dont_write_bytecode = True
        with TemporaryDirectory(prefix="r95-stage-", dir=target.parent) as tmp:
            work = Path(tmp) / "work"
            work.mkdir(mode=0o700)
            counts = restore(work, args.archives.resolve(), args.raw_audit, sources)
            if args.smoke:
                smoke(work, args.raw_audit)
            require(not target.exists(), "--workspace already exists")
            work.rename(target)
        print(f"Restored owner-authorized R95 replay tree to {target}; verified 5 exact R94 actor archives.")
        if counts:
            dev, raw, metrics = counts
            print(f"Verified {dev} existing development configurations, {raw} readable raw parts and {metrics} metrics shards.")
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError, AssertionError) as error:
        p.exit(1, f"R95 replay staging stopped: {error or 'pinned archive assertions did not match'}\n")


if __name__ == "__main__":
    main()
