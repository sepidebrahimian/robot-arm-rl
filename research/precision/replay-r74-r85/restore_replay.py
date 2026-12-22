"""Restore verified R82–R85 replay inputs supplied locally by the owner.

This stages bytes only. It never trains, opens a new test lock, makes network
requests, or writes to the Git checkout.
"""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json
import re
import sys

HERE = Path(__file__).resolve().parent
RELEASES = {
    82: "3983763901625ef2131d8964a1b4d9cdd10f9977e44a32d519d54b10199263ec",
    83: "91121a85e70c63be23f3fc7ab9fa0ec359305542d5538500d7559cdcc86899ef",
    84: "f4d6171212bd31005eb2e1487688a3fbc2e5271d8d3800495177603938dc3d50",
    85: "f485659929557f175f4b479b4f4b976607b0c202ed90ac4d2c35a4ad7c186f68",
}
STUDY_ZIP = re.compile(r"(R\d+[A-Z]?)-[^/]+\.zip\Z", re.I)


def digest(blob):
    return sha256(blob).hexdigest()


def read_source_manifest():
    records = json.loads((HERE / "SOURCE-MANIFEST.json").read_text())["entries"]
    for path, meta in records.items():
        relative = PurePosixPath(path)
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "work":
            raise ValueError(f"Bad source path: {path}")
        data = (HERE / path).read_bytes()
        if digest(data) != meta["sha256"]:
            raise ValueError(f"Source differs from recorded archived bytes: {path}")
        yield path, data


class Stager:
    def __init__(self, tree, include_raw):
        self.tree = tree
        self.include_raw = include_raw
        self.archives = {}

    def put(self, rel, data):
        p = PurePosixPath(rel)
        if p.is_absolute() or ".." in p.parts or "\\" in rel or not p.name:
            raise ValueError(f"Unsafe archive member: {rel}")
        target = self.tree.joinpath(*p.parts)
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError(f"Conflicting checked bytes at {rel}")
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def lineage(self, name, data):
        """Expand the earlier, nested frozen protocol and lock packages."""
        match = STUDY_ZIP.fullmatch(name)
        if not match:
            raise ValueError(f"Unexpected study package: {name}")
        loc = match.group(1).lower()
        h = digest(data)
        if name in self.archives:
            if self.archives[name] != h:
                raise ValueError(f"Two incompatible versions of {name}")
            return
        self.archives[name] = h
        self.put(name if loc == "r71" else f"{loc}/{name}", data)
        with ZipFile(BytesIO(data)) as z:
            for n in z.namelist():
                if n.endswith("/"):
                    continue
                blob = z.read(n)
                fname = PurePosixPath(n).name
                if n.startswith("work/"):
                    self.put(n.removeprefix("work/"), blob)
                elif (n.startswith("base/") or "/" not in n) and STUDY_ZIP.fullmatch(fname):
                    self.lineage(fname, blob)
                elif n.startswith("run/") or (loc == "r77c" and name == "R77C-trace-compatibility.zip"):
                    self.put(f"{loc}/{n}", blob)
                else:
                    self.put(n, blob)

    def finish_pack(self, stage, name, data):
        """Recover compatible new-stage evidence to its checked original layout."""
        if name.endswith("-protocol-frozen.zip"):
            self.lineage(name, data)
            return
        loc = f"r{stage}"
        self.put(f"{loc}/{name}", data)
        with ZipFile(BytesIO(data)) as z:
            for n in z.namelist():
                if n.endswith("/"):
                    continue
                base = PurePosixPath(n).name
                if n.startswith("run/"):
                    self.put(f"{loc}/{n}", z.read(n))
                elif "-block-" in base and base.endswith(".zip"):
                    if self.include_raw:
                        self.put(f"{loc}/{base}", z.read(n))
                elif "/" not in n and STUDY_ZIP.fullmatch(n):
                    self.finish_pack(stage, n, z.read(n))
                elif "/" not in n:
                    self.put(f"{loc}/{n}", z.read(n))

    def complete(self, stage, path):
        data = path.read_bytes()
        if digest(data) != RELEASES[stage]:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")
        loc = f"r{stage}"
        self.put(f"{loc}/{path.name}", data)
        with ZipFile(BytesIO(data)) as z:
            for n in z.namelist():
                if n.endswith("/"):
                    continue
                base = PurePosixPath(n).name
                if n.startswith(("main/", "execution/", "recovery/")) and base.endswith(".zip"):
                    self.finish_pack(stage, base, z.read(n))
                elif n.startswith("raw/") and "-block-" in base and base.endswith(".zip"):
                    if self.include_raw:
                        self.put(f"{loc}/{base}", z.read(n))
                elif "/" not in n:
                    self.put(f"{loc}/{n}", z.read(n))


def run(args):
    list(read_source_manifest())
    if args.check_source:
        print("Source manifest verified; no runtime inputs read.")
        return
    if not args.archives or not args.workspace:
        raise ValueError("--archives and --workspace are required unless --check-source is used")
    target = args.workspace.resolve()
    if target.exists() or target == HERE or HERE in target.parents:
        raise ValueError("--workspace must be a new directory outside the source snapshot")
    archive_dir = args.archives.resolve()
    if not target.parent.is_dir():
        raise ValueError("--workspace parent must already exist")
    sources = []
    for stage in range(82, args.through + 1):
        p = archive_dir / f"R{stage}-complete-audited.zip"
        if not p.is_file():
            raise ValueError(f"Missing authorized local input: {p.name}")
        sources.append((stage, p))

    with TemporaryDirectory(prefix="replay-stage-", dir=target.parent) as tmp:
        tree = Path(tmp) / "work"
        tree.mkdir()
        staging = Stager(tree, args.include_raw)
        for stage, file in sources:
            staging.complete(stage, file)
        # Compare any source that was both staged by the archive and tracked in Git.
        # Removed private data and the old simulator lineage are never copied into Git.
        for path, data in read_source_manifest():
            staging.put(path.removeprefix("work/"), data)
        if target.exists():
            raise ValueError("--workspace already exists")
        tree.rename(target)
    print(f"Restored R82–R{args.through} into {target}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check-source", action="store_true", help="Only check the tracked-source hashes")
    parser.add_argument("--archives", type=Path, help="Local folder of original complete-audited ZIPs")
    parser.add_argument("--workspace", type=Path, help="New directory for the staged experiment tree")
    parser.add_argument("--through", type=int, choices=range(82, 86), default=85)
    parser.add_argument("--include-raw", action="store_true", help="Stage existing archived route blocks (never rerun them)")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Replay staging stopped: {error}\n")


if __name__ == "__main__":
    main()

