"""Verify R94 sources and stage exact owner-local archives without running an experiment."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile
import json
import os
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
COMPACT = "R94-results-and-replay.zip"
INDEX = "R94-durable-archive-manifest.json"
PROTOCOL = "R94-protocol-frozen.zip"
TRANSPORT_INDEX = "R94-raw-transport-index.json"
VALIDATION_INDEX = "R94-validation-metrics-index.json"
PINS = {
    COMPACT: "e07e213ecd6c1a4a82902186233626e67753c7dcc9a9d6f9647af7bf7349c753",
    INDEX: "6f90aa7d2f6127d954e6ca4b5a02513aeceb2b8bd7b5b498e5e2efa48eed1d8d",
    PROTOCOL: "0a9bb1bcf6b3793d5407b374e13dec426583682520ad8ede2d9b62be25c85b77",
}
SOURCE = {"analysis94.py", "plant94.py", "evaluate94.py", "run_r94.py", "train94.py",
          "transport94.py", "PROTOCOL.md", "REPLAY.md"}
ARCHIVES = {
    "frozen": PROTOCOL,
    "lock": "R94-qualification-locked.zip",
    "fixture": "R94-preflight.zip",
    "development": "R94-development-inputs.zip",
    "selection": "R94-validation-selection.zip",
    "test-fit": "R94-qualification-fits.zip",
}
CHECKPOINT_NAME = re.compile(r"R94-seed-[0-9]+-step-(12000|24000|36000|48000)\.zip")
OUTCOMES = ("R94-summary.json", "R94-audit.json", "R94-episode-results.jsonl")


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
    require(set(sources) == SOURCE, "Unexpected set of public R94 source files")
    for name, h in sources.items():
        blob = (HERE / name).read_bytes()
        require(digest(blob) == h, f"{name} differs from the versioned public source")
        if name.endswith(".py"):
            compile(blob, name, "exec", dont_inherit=True)
    return sources


def helper(name):
    file = HERE / "transport94.py" if name == "transport" else HERE.parent / f"forward-{name}" / "prepare_replay.py"
    spec = spec_from_file_location(name + "_replay", file)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checked_bytes(blob, row, name):
    require(len(blob) == row["bytes"] and digest(blob) == row["sha256"],
            f"{name} differs from its original indexed bytes")
    return blob


def transfer(path, index):
    name = index["name"]
    require(Path(name).name == name, "Unsafe transfer filename")
    require(index["sha256"] == index["verified_drive_sha256"], f"{name} lacks the matching original transfer checksum")
    return checked_bytes((path / name).read_bytes(), index, name)


def stage_checkpoints(work, archives, index, z, members, save, open_mem):
    selection = json.loads((work / "run/validation-selection.json").read_bytes())
    frozen = (work / "run/frozen.json").read_bytes()
    require(selection["frozen_sha"] == digest(frozen), "Checkpoint selection belongs to a different freeze")
    require(selection["fixed_qualification_lock_sha"] == digest((work / "run/qualification-lock.json").read_bytes()),
            "Checkpoint selection belongs to a different qualification lock")
    require(selection["qualification_has_not_been_opened"] and selection["Singletest_selection_forbidden"],
            "Validation selection was not locked before qualification")
    actors = selection["actors"]
    expected = {r["name"]: r for r in index["training_checkpoint_receipts"] if r["selected"]}
    require(len(actors) == len(expected) == 5 and {a["file"] for a in actors.values()} == set(expected),
            "Checkpoint manifest does not match all five validation-selected actors")
    for key, a in actors.items():
        filename = a["file"]
        require(CHECKPOINT_NAME.fullmatch(filename), "Unexpected checkpoint filename")
        row = expected[filename]
        require(a["sha"] == row["sha256"] and a["seed"] == int(key) == row["seed"] and a["segment"] == row["segment"],
                "Checkpoint manifest/selection mismatch")
        blob = transfer(archives / "checkpoints", row)
        receipt_name = "run/" + filename.removesuffix(".zip") + "-receipt.json"
        receipt = checked_bytes(z.read(receipt_name), members[receipt_name], receipt_name)
        receipt_obj = json.loads(receipt)
        # Read only JSON metadata and check ZIP bytes; do not deserialize any pickle or model.
        with open_mem(blob) as ckpt:
            require(set(ckpt.namelist()) == {"meta.json", "model.zip", "replay.pkl", "rng.pt"}
                    and len(ckpt.namelist()) == 4 and ckpt.testzip() is None,
                    "Unexpected or damaged selected checkpoint members")
            meta = json.loads(ckpt.read("meta.json"))
        require(meta["seed"] == a["seed"] and meta["segment_index"] == a["segment"]
                and meta["frozen_sha"] == selection["frozen_sha"],
                "Selected checkpoint metadata does not match its provenance")
        require(receipt_obj["zip_sha"] == a["sha"] and receipt_obj["frozen_sha"] == selection["frozen_sha"]
                and receipt_obj["bytes"] == len(blob), "Checkpoint receipt provenance mismatch")
        save(filename, blob)
        save(receipt_name, receipt)


def stage_validation(work, archives, index, open_mem):
    v = json.loads((work / VALIDATION_INDEX).read_bytes())
    selection = json.loads((work / "run/validation-selection.json").read_bytes())
    shards = v["shards"]
    manifest = {s["name"]: s for s in index["validation_results"]}
    expected = [f"R94-validation-metrics-{i:02d}.zip" for i in range(9)]
    require([r["name"] for r in shards] == expected and set(expected) == set(manifest),
            "Unexpected validation shard order or membership")
    h = sha256()
    rows = 0
    with (work / "run/validation-case-metrics.jsonl").open("xb") as target:
        for i, row in enumerate(shards):
            name = row["name"]
            m = manifest[name]
            payload = f"validation-case-metrics-{i:02d}.jsonl"
            require(all(row[k] == m[k] for k in ("bytes", "sha256", "payload_name", "payload_sha256", "rows"))
                    and row["payload_name"] == payload, "Validation transfer index mismatch")
            with open_mem(transfer(archives / "validation", m)) as archive:
                require(archive.namelist() == [payload] and archive.testzip() is None, "Damaged validation shard")
                data = archive.read(payload)
            require(digest(data) == row["payload_sha256"] and data.count(b"\n") == row["rows"]
                    and data.endswith(b"\n"), "Validation payload mismatch")
            target.write(data)
            h.update(data)
            rows += row["rows"]
    require(rows == v["total_rows"] == selection["validation_episode_count"]
            and h.hexdigest() == v["recombined_sha256"] == selection["validation_case_metrics_sha"]
            == index["validation_exact_recombined_sha256"], "Recombined validation archive differs from the pre-holdout record")
    return len(shards)


def stage_routes(work, archives, index):
    # This pinned helper reconstructs data containers; it never scores or integrates a trajectory.
    transport = helper("transport")
    v = json.loads((work / TRANSPORT_INDEX).read_bytes())
    rows, entries = index["qualification_raw_route_delay"], v["route_blocks"]
    raw = archives / "raw-routes"
    require(v["number_of_canonical_routes"] == len(rows) == len(entries) == 36
            and v["canonical_score_inputs_unchanged"] and v["packaging_only"],
            "Unexpected raw route count or transport version")
    rebuilt = 0
    for i, (row, info) in enumerate(zip(rows, entries, strict=True)):
        name = f"R94-test-block-{i:02d}.zip"
        original, parts = info["canonical"], info["transport_parts"]
        refs = row["drive_transfer_archives"]
        require(info["block"] == i and row["name"] == original["name"] == name
                and all(row[k] == original[k] for k in ("bytes", "sha256", "number_of_rows"))
                and row["number_of_rows"] == 252
                and info["byte_reconstruction_verified"] and row["canonical_byte_reconstruction_verified"]
                and not info["policy_or_score_change"], "Canonical route manifest mismatch")
        dest = work / name
        if not parts:
            require(info["uses_original_for_transfer"] and len(refs) == 1
                    and all(refs[0][k] == original[k] for k in ("name", "bytes", "sha256")),
                    "Direct transfer index mismatch")
            dest.write_bytes(transfer(raw, refs[0]))
        else:
            require(not info["uses_original_for_transfer"] and len(refs) == len(parts) == 2,
                    "Split transfer index mismatch")
            for j, (chunk, ref) in enumerate(zip(parts, refs, strict=True)):
                fname = f"R94-test-block-{i:02d}-part-{j+1}.zip"
                require(chunk["name"] == fname and chunk["individually_readable"]
                        and chunk["sha256"] == ref["verified_drive_sha256"]
                        and all(chunk[k] == ref[k] for k in ("name", "bytes", "sha256", "row_start", "row_end_exclusive")),
                        "Split transfer provenance mismatch")
            present = [(raw / chunk["name"]).is_file() for chunk in parts]
            if any(present):
                require(all(present), f"{name} requires both readable halves")
                for ref in refs:
                    transfer(raw, ref)
                transport.restore(raw, info, dest)
                rebuilt += 1
            else:
                # The exact owner Library canonical is an alternative when no halves were supplied.
                dest.write_bytes(checked_bytes((raw / name).read_bytes(), original, name))
        require(dest.stat().st_size == original["bytes"] and transport.h(dest) == original["sha256"],
                f"{name} differs from its original canonical bytes")
    return len(rows), rebuilt


def restore(work, archives, with_raw, sources):
    r93, old = map(helper, ("r93", "r86"))
    # R94 depends on the exact R93 result package and frozen native back end.
    r93.restore(work, archives, False, r93.check_source())
    r93_pack = r93.checked(r93.COMPACT, (archives / r93.COMPACT).read_bytes())
    old.write_once(work, "r93/" + r93.COMPACT, r93_pack)

    index = json.loads(checked(INDEX, (archives / INDEX).read_bytes()))
    members = index["compact_members"]
    require(index["compact"]["sha256"] == index["compact"]["verified_drive_sha256"] == PINS[COMPACT],
            "Manifest does not describe the original compact archive")
    compact = checked(COMPACT, (archives / COMPACT).read_bytes())
    require(len(compact) == index["compact"]["bytes"], "Compact archive byte count differs")

    def save(rel, blob):
        old.write_once(work, "r94/" + rel, blob)

    stage = work / "r94"
    with old.open_mem(compact) as z:
        require(set(z.namelist()) == set(members) and len(z.namelist()) == len(members), "Compact manifest mismatch")

        def read(name):
            return checked_bytes(z.read(name), members[name], name)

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
        for name in ("transport94.py", TRANSPORT_INDEX, VALIDATION_INDEX):
            save(name, read(name))
        for name, h in sources.items():
            exact = read(name)
            require((stage / name).read_bytes() == exact and (name == "PROTOCOL.md" or digest(exact) == h),
                    f"{name} differs from the original frozen source")
        if with_raw:
            stage_checkpoints(stage, archives, index, z, members, save, old.open_mem)
    require(not any((stage / "run" / n).exists() for n in OUTCOMES), "Qualification output was unexpectedly restored")
    if not with_raw:
        return None
    validation_shards = stage_validation(stage, archives, index, old.open_mem)
    canonicals, rebuilt = stage_routes(stage, archives, index)
    return validation_shards, canonicals, rebuilt


def smoke(work, with_raw):
    with TemporaryDirectory(prefix="r94-mpl-") as mpl:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=mpl, TMPDIR=mpl)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONOPTIMIZE", None)
        subprocess.run([sys.executable, "-B", "r94/run_r94.py", "--help"], cwd=work, env=env, check=True)
        code = (
            "import sys; sys.path.insert(0,'r94'); import run_r94 as r; "
            "record=r.frozen(); r.durable('test-fit'); pre=r.load(r.D/'preflight.json'); "
            "assert pre['qualified'] and pre['no_real_training_seed_used'] and pre['exact_existing_native_zero_case_holds']==3200; "
            "assert record['qualification_trials']==9072 and len(r.ROLES)==9; "
            "assert not (r.D/'R94-summary.json').exists(); "
        )
        if with_raw:
            code += (
                "selection, actors=r.selected(); assert len(actors)==5; "
                "assert r.sha(r.D/'validation-case-metrics.jsonl')==selection['validation_case_metrics_sha']; "
                "assert len(list(r.P.glob('R94-test-block-*.zip')))==36; "
            )
        code += "print('Verified original R94 CLI and locked archive provenance. No training, audit, or other runner stage was called.')"
        subprocess.run([sys.executable, "-B", "-c", code], cwd=work, env=env, check=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--check-source", action="store_true", help="Check public source and protocol without owner archives")
    p.add_argument("--archives", type=Path, help="Local directory with owner-authorized unchanged archives")
    p.add_argument("--workspace", type=Path, help="New directory outside the clone for the private restore")
    p.add_argument("--raw-audit", action="store_true", help="Stage exact selected models, validation and raw traces; do not run the audit")
    p.add_argument("--smoke", action="store_true", help="Check the original CLI and exact provenance; no model deserialization")
    args = p.parse_args()
    try:
        require(not sys.flags.optimize, "Do not use python -O; pinned archive checks require assertions")
        sources = check_source()
        if args.check_source:
            print(f"Verified {len(sources)} public R94 source and protocol files.")
            return
        require(args.archives and args.workspace, "--archives and --workspace are required")
        target = args.workspace.resolve()
        require(target.parent.is_dir() and not target.exists() and target != REPO and REPO not in target.parents,
                "--workspace must be a new directory outside the clone with an existing parent")
        sys.dont_write_bytecode = True
        with TemporaryDirectory(prefix="r94-stage-", dir=target.parent) as tmp:
            work = Path(tmp) / "work"
            work.mkdir(mode=0o700)
            counts = restore(work, args.archives.resolve(), args.raw_audit, sources)
            if args.smoke:
                smoke(work, args.raw_audit)
            require(not target.exists(), "--workspace already exists")
            work.rename(target)
        print(f"Restored owner-authorized R94 replay tree to {target} (no new experiment).")
        if counts:
            val, routes, rebuilt = counts
            print(f"Verified 5 selected actor archives, {val} validation shards, and {routes} canonical routes; {rebuilt} rebuilt from readable halves.")
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError, AssertionError) as error:
        p.exit(1, f"R94 replay staging stopped: {error or 'pinned archive assertions did not match'}\n")


if __name__ == "__main__":
    main()
