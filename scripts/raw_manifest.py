"""Emit a manifest of ``data/raw`` so a re-download can be verified.

``data/raw`` is gitignored: the sources are tens of gigabytes of licensed
CRSP / Compustat data that must not be redistributed.  What the repo *can*
carry is a fingerprint of each file, so a fresh download can be checked
against the snapshot the backtests were run on.

    python scripts/raw_manifest.py
    python scripts/raw_manifest.py --sha256
    python scripts/raw_manifest.py --sha256 --out docs/raw_manifest.json

Hashing the 56 GB CRSP export takes a few minutes; leaving ``--sha256`` off
still gives sizes and mtimes, which catch most download mistakes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

DEFAULT_ROOT = Path("data/raw")
_CHUNK = 8 << 20  # 8 MiB


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def build(root: Path, *, hash_files: bool) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        stat = path.stat()
        row = {
            "path": path.relative_to(root).as_posix(),
            "bytes": stat.st_size,
            "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        }
        if hash_files:
            row["sha256"] = sha256_of(path)
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fingerprint the local data/raw sources.")
    parser.add_argument("--root", default=str(DEFAULT_ROOT), help="directory to scan")
    parser.add_argument("--sha256", action="store_true",
                        help="compute checksums (slow on multi-GB files)")
    parser.add_argument("--out", default=None, help="write JSON manifest here")
    args = parser.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        raise SystemExit(f"not a directory: {root}")

    rows = build(root, hash_files=args.sha256)
    total = sum(r["bytes"] for r in rows)
    print(f"{len(rows)} files, {total / 1e9:.2f} GB under {root}")
    for row in rows:
        print(f"  {row['bytes'] / 1e6:10.1f} MB  {row['path']}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "root": root.as_posix(),
            "generated": datetime.now().isoformat(timespec="seconds"),
            "hashed": args.sha256,
            "total_bytes": total,
            "files": rows,
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"written {out}")


if __name__ == "__main__":
    main()
