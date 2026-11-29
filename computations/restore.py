"""List, verify or extract the optimization history, including numerical checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from contextlib import ExitStack
from fnmatch import fnmatchcase
from functools import lru_cache
from pathlib import Path, PurePosixPath

BASE = Path(__file__).resolve().parent


def digest(stream):
    result = hashlib.sha256()
    while block := stream.read(1024 * 1024):
        result.update(block)
    return result.hexdigest()


def verify_digest(actual, expected, name):
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {name}: {actual} != {expected}")


def decompress_fn():
    try:
        from compression import zstd
        return zstd.decompress
    except ImportError:
        try:
            import zstandard
        except ImportError as error:
            raise SystemExit(
                "To read the numerical data, install zstandard "
                "(python -m pip install zstandard) or use Python 3.14 or newer."
            ) from error
        return zstandard.ZstdDecompressor().decompress


def validated_relative(name):
    parts = PurePosixPath(name).parts
    if not parts or parts[0] == "/" or ".." in parts or "\\" in name or ":" in name:
        raise ValueError(f"Invalid relative path: {name}")
    return Path(*parts)


def main():
    parser = argparse.ArgumentParser(__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="list logical file paths")
    action.add_argument("--check", action="store_true", help="verify selected files without writing them")
    action.add_argument("--extract", type=Path, metavar="DIR", help="extract to a new, empty directory")
    parser.add_argument("--select", action="append", metavar="GLOB", help="path pattern (repeatable)")
    parser.add_argument("--volumes", type=Path, default=BASE / "volumes", help="location of the zstpack files")
    args = parser.parse_args()
    with (BASE / "catalog.json").open(encoding="utf8") as stream:
        index = json.load(stream)
    paths = index["paths"]
    selected = [name for name in sorted(paths) if not args.select or any(fnmatchcase(name, g) for g in args.select)]
    if not selected:
        parser.error("No matching path.")
    if args.list:
        for name in selected:
            print(name)
        return
    if args.extract:
        args.extract.mkdir(parents=True, exist_ok=True)
        if any(args.extract.iterdir()):
            parser.error("The output directory must be empty.")
    if not args.select:
        for name, expected in index["volumes"].items():
            with (args.volumes / validated_relative(name)).open("rb") as stream:
                verify_digest(digest(stream), expected, name)

    def resolve(name):
        seen = set()
        while "alias" in paths[name]:
            if name in seen:
                raise ValueError(f"Alias cycle: {name}")
            seen.add(name)
            name = paths[name]["alias"]
        return name, paths[name]

    decoder = None
    with ExitStack() as inputs:
        volumes = {}

        @lru_cache(maxsize=8)
        def get_chunk(key):
            nonlocal decoder
            number, offset, length, expanded = index["chunks"][key]
            volume_name = f"{number:04d}.zstpack"
            if volume_name not in index["volumes"]:
                raise ValueError(f"Missing volume entry for {volume_name}")
            if number not in volumes:
                volumes[number] = inputs.enter_context((args.volumes / volume_name).open("rb"))
            source = volumes[number]
            source.seek(offset)
            if decoder is None:
                decoder = decompress_fn()
            block = decoder(source.read(length))
            if len(block) != expanded:
                raise ValueError(f"Invalid expanded size for block {key}")
            verify_digest(hashlib.sha256(block).hexdigest(), key, f"block {key}")
            return block

        verified = set()
        verified_sources = set()
        for name in selected:
            canonical, entry = resolve(name)
            relative = validated_relative(name)
            with ExitStack() as stack:
                target = None
                if args.extract:
                    dest = args.extract / relative
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    target = stack.enter_context(dest.open("xb"))
                if entry.get("source"):
                    if target is None and canonical in verified_sources:
                        continue
                    p = BASE / "source" / validated_relative(canonical)
                    with p.open("rb") as stream:
                        verify_digest(digest(stream), entry["sha256"], canonical)
                        if p.stat().st_size != entry["size"]:
                            raise ValueError(f"Invalid source size for {canonical}")
                        if target:
                            stream.seek(0)
                            shutil.copyfileobj(stream, target)
                    verified_sources.add(canonical)
                else:
                    obj = entry["object"]
                    if target is None and obj in verified:
                        continue
                    expected_len, chunks = index["objects"][obj]
                    total = 0
                    checksum = hashlib.sha256()
                    for key in chunks:
                        block = get_chunk(key)
                        checksum.update(block)
                        total += len(block)
                        if target:
                            target.write(block)
                    if total != expected_len:
                        raise ValueError(f"Invalid assembled size for {name}")
                    verify_digest(checksum.hexdigest(), obj, name)
                    verified.add(obj)
    print(f"Verified {len(selected)} paths ({len(verified_sources)} source paths and "
          f"{len(verified)} unique binary or tabular objects).")


if __name__ == "__main__":
    main()
