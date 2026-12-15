"""Freeze a v10 baseline using SQLite backup (including committed WAL pages)."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def snapshot(source: Path, dest: Path):
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as src:
        dest.touch(exist_ok=False)
        with closing(sqlite3.connect(dest)) as dst:
            src.backup(dst, pages=2048)
            data = dict(
                dst.execute(
                    "SELECT key,value FROM meta WHERE key IN "
                    "('schema_version','embedder','fts_segmenter')"
                )
            )
            data["units"] = list(dst.execute("SELECT status,count(*) FROM units GROUP BY status"))
    with dest.open("rb") as stream:
        data["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    dest.with_suffix(".baseline.json").write_text(json.dumps(data), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    snapshot(args.source, args.dest)
