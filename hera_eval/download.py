"""Install and verify the HERA scene archives without a dataset client."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from hera_eval import paths
from hera_eval.splits import split_episodes

DATASET = "Metacognition-AI/hera-scenes"
RECEIPTS = ".installed_archives.json"


def fetch(url):
    request = Request(url)
    if token := os.getenv("HF_TOKEN"):
        # Do not forward credentials on redirects to an object store.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urlopen(request, timeout=120)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local(root, name):
    path = root / name
    if Path(name).is_absolute() or ".." in Path(name).parts or not path.resolve().is_relative_to(root):
        raise ValueError(f"unsafe asset path: {name}")
    return path


def verify(root, receipts):
    index = root / "FILES_SHA256.json"
    if index.is_file():
        data = json.loads(index.read_text())
        files = data.get("files", data) if isinstance(data, dict) else data
        if isinstance(files, list):
            files = {item["path"]: item["sha256"] for item in files}
    else:
        files = {name: sha for entry in receipts.values() for name, sha in entry["files"].items()}
    if not files:
        raise ValueError(f"no file checksums or installation receipts in {root}")
    for name, expected in files.items():
        if isinstance(expected, dict):
            expected = expected["sha256"]
        if digest(local(root, name)) != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
    print(f"Verified {len(files)} files in {root}")


def extract(archive, root, staging):
    # A private staging directory keeps an interrupted extraction out of the live tree.
    with subprocess.Popen(["zstd", "-dc", archive], stdout=subprocess.PIPE) as decoder:
        try:
            subprocess.run(["tar", "-xf", "-", "-C", staging, "--no-same-owner", "--no-same-permissions"],
                           stdin=decoder.stdout, check=True)
        finally:
            decoder.stdout.close()
        if decoder.wait():
            raise ValueError(f"zstd failed for {archive.name}")
    files = {}
    for path in sorted(staging.rglob("*")):
        name = path.relative_to(staging).as_posix()
        if path.is_symlink() or name == RECEIPTS:
            raise ValueError(f"unexpected archive member: {name}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"expected regular file: {name}")
        target = local(root, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        files[name] = digest(path)
        path.replace(target)
    if not files:
        raise ValueError(f"empty archive: {archive.name}")
    return files


def install(root, base, record, receipts, keep):
    name = record["path"]
    expected, size = record["sha256"].lower(), record["size_bytes"]
    archive = local(root, name)
    old = receipts.get(name, {})
    if old.get("sha256") == expected and old.get("size_bytes") == size and old.get("files") and all(
            local(root, p).is_file() for p in old["files"]):
        print(f"Already installed {name}")
        return
    with tempfile.TemporaryDirectory(dir=root) as temp:
        temp = Path(temp)
        if not (archive.is_file() and archive.stat().st_size == size and digest(archive) == expected):
            partial = temp / "download"
            sha = hashlib.sha256()
            with fetch(f"{base}/{name}") as remote, partial.open("wb") as output:
                while block := remote.read(1024 * 1024):
                    sha.update(block)
                    output.write(block)
            if partial.stat().st_size != size or sha.hexdigest() != expected:
                raise ValueError(f"size or SHA-256 mismatch: {name}")
            archive.parent.mkdir(parents=True, exist_ok=True)
            partial.replace(archive)
        staging = temp / "extracted"
        staging.mkdir()
        files = extract(archive, root, staging)
        receipts[name] = {"size_bytes": size, "sha256": expected, "files": files}
        receipt = temp / RECEIPTS
        receipt.write_text(json.dumps(receipts, indent=2, sort_keys=True) + "\n")
        receipt.replace(root / RECEIPTS)
        if not keep:
            archive.unlink()


def selection(args, base):
    if args.offline:
        scenes = {}
        for episode in split_episodes():
            layout = episode.split("@")[1]
            scenes.setdefault(layout, {"path": f"scenes/{layout}.tar.zst", "episodes": []})["episodes"].append(episode)
        common = {"path": "objects_robots.tar.zst"}
    else:
        with fetch(f"{base}/RELEASE_MANIFEST.json") as stream:
            manifest = json.load(stream)
        if manifest["schema_version"] != "hera-assets-release/v1":
            raise ValueError("unsupported scene release schema")
        common, scenes = manifest["common_archive"], manifest["scene_archives"]
    selected = set(args.scene or [])
    for episode in args.episode or []:
        layout = episode.partition("@")[2]
        if layout not in scenes or episode not in scenes[layout]["episodes"]:
            raise ValueError(f"unknown episode: {episode}")
        selected.add(layout)
    unknown = selected - scenes.keys()
    if unknown:
        raise ValueError(f"unknown layouts: {sorted(unknown)}")
    records = [common] + [scenes[key] for key in sorted(selected or scenes)]
    for record in records:
        if not re.fullmatch(r"(?:scenes/[\w-]+|objects_robots)\.tar\.zst", record["path"]):
            raise ValueError(f"invalid archive path: {record['path']}")
        if not args.offline and (not re.fullmatch(r"[\da-fA-F]{64}", record["sha256"])
                                 or not isinstance(record["size_bytes"], int) or record["size_bytes"] <= 0):
            raise ValueError(f"invalid archive metadata: {record['path']}")
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(prog="hera-eval download-assets", description=__doc__)
    parser.add_argument("--repo", default=os.getenv("HERA_HF_DATASET", DATASET))
    parser.add_argument("--base-url", help="mirror containing RELEASE_MANIFEST.json")
    parser.add_argument("--dest", type=Path, default=os.getenv("HERA_ASSET_ROOT") or paths.assets_root())
    filters = parser.add_mutually_exclusive_group()
    filters.add_argument("--all", action="store_true", help="all layouts (default)")
    filters.add_argument("--scene", nargs="+", metavar="LAYOUT")
    filters.add_argument("--episode", nargs="+", metavar="EPISODE")
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--offline", action="store_true", help="preview from the bundled split without fetching")
    parser.add_argument("--verify", action="store_true", help="verify installed files locally and exit")
    args = parser.parse_args(argv)
    root = args.dest.expanduser().resolve()
    base = (args.base_url or f"https://huggingface.co/datasets/{args.repo}/resolve/main").rstrip("/")
    if args.offline and not (args.dry_run or args.verify):
        parser.error("--offline requires --dry-run or --verify")
    try:
        receipt = root / RECEIPTS
        receipts = json.loads(receipt.read_text()) if receipt.is_file() else {}
        if args.verify:
            verify(root, receipts)
            return 0
        for record in selection(args, base):
            print(f"{base}/{record['path']}", flush=True)
            if not args.dry_run:
                root.mkdir(parents=True, exist_ok=True)
                install(root, base, record, receipts, args.keep_archives)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
