"""Disposable packed float32 vectors for large on-disk libraries.

The SQLite keys remain authoritative. A file contains the normalized matrix in key order,
then JSON row labels and a fixed-size footer. No Python objects are deserialized. A unique
token in SQLite ties the file to a particular snapshot, even across restores and restarts.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import struct
import tempfile
from pathlib import Path

import numpy as np

MIN_BYTES = 64 << 20
_FOOTER = struct.Struct("<8s16sQQ32s")
_MAGIC = b"AXVEC001"
_TOKEN = "vector_cache:token"
_ROWS = "SELECT unit_id, kind, vector FROM keys WHERE vector IS NOT NULL ORDER BY seq"
Packed = tuple[np.ndarray, list[tuple[str, str]]]


def _token(conn: sqlite3.Connection) -> bytes | None:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (_TOKEN,)).fetchone()
    return bytes.fromhex(row[0]) if row else None


def _register(conn: sqlite3.Connection) -> bytes | None:
    # Invalidation is part of the key write, so it also follows rollbacks, raw SQL
    # and writes by older clients. Ordinary session and usage writes leave it intact.
    for op in ("INSERT", "UPDATE", "DELETE"):
        conn.execute(
            f"""CREATE TRIGGER IF NOT EXISTS invalidate_vectors_{op} AFTER {op} ON keys
                BEGIN DELETE FROM meta WHERE key='{_TOKEN}'; END"""
        )
    conn.execute("INSERT OR IGNORE INTO meta VALUES (?, lower(hex(randomblob(16))))", (_TOKEN,))
    return _token(conn)


def _read(path: Path, token: bytes) -> Packed | None:
    try:
        with path.open("rb") as src:
            end = src.seek(-_FOOTER.size, os.SEEK_END)
            magic, generation, count, dim, digest = _FOOTER.unpack(src.read())
            offset = count * dim * 4
            if magic != _MAGIC or generation != token or not 0 < offset < end:
                return None
            src.seek(offset)
            labels = src.read(end - offset)
            if hashlib.sha256(labels).digest() != digest:
                return None
            rows = json.loads(labels)
            if len(rows) != count:
                return None
            matrix = np.memmap(src, dtype=np.float32, mode="r", shape=(count, dim))
            return matrix, rows
    except (OSError, ValueError, struct.error):
        return None


def _write(conn: sqlite3.Connection, path: Path, token: bytes, width: int) -> None:
    rows = []
    # Stream through SQLite once. Keeping all BLOBs, their array views and a second
    # normalized matrix simultaneously can exhaust memory before the last library loads.
    pending = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=path.name + ".", delete=False
        ) as tmp:
            pending = Path(tmp.name)
            cursor = conn.execute(_ROWS)
            while batch := cursor.fetchmany(1024):
                blobs = []
                for uid, kind, blob in batch:
                    if len(blob) == width:
                        rows.append((uid, kind))
                        blobs.append(blob)
                if not blobs:
                    continue
                matrix = np.frombuffer(b"".join(blobs), np.float32).reshape(len(blobs), -1)
                # Match the in-memory index's per-row norm, including its rounding.
                norms = np.fromiter(map(np.linalg.norm, matrix), dtype=np.float32)
                norms[norms == 0] = 1
                tmp.write(matrix / norms[:, None])
            labels = json.dumps(rows, separators=(",", ":")).encode()
            tmp.write(labels)
            tmp.write(_FOOTER.pack(
                _MAGIC, token, len(rows), width // 4, hashlib.sha256(labels).digest()
            ))
        if _token(conn) == token:
            os.replace(pending, path)
    finally:
        if pending:
            pending.unlink(missing_ok=True)


def packed_vectors(conn: sqlite3.Connection, db: str) -> Packed | None:
    """Best effort. Never publish an uncommitted snapshot or require a writable cache."""
    if db == ":memory:" or conn.in_transaction:
        return None
    path = Path(db + ".vectors")
    try:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            return None
        token = _token(conn)
        if token and (cached := _read(path, token)) is not None:
            return cached
        # Do not replace an unrelated file that happens to use the same suffix.
        if path.exists():
            with path.open("rb") as src:
                src.seek(-_FOOTER.size, os.SEEK_END)
                if src.read(len(_MAGIC)) != _MAGIC:
                    return None
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        if conn.execute("PRAGMA page_count").fetchone()[0] * page_size < MIN_BYTES:
            return None
        # COUNT(*) can use the narrow keys_unit index. Treat it as an upper bound.
        count = conn.execute("SELECT count(*) FROM keys").fetchone()[0]
        if not count:
            return None
        mmap_size = conn.execute("PRAGMA mmap_size").fetchone()
        if mmap_size and not mmap_size[0]:
            conn.execute("PRAGMA mmap_size=2147418112")
        last = conn.execute(
            "SELECT length(vector) FROM keys WHERE vector IS NOT NULL ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        if not last or not last[0] or last[0] % 4 or last[0] * count < MIN_BYTES:
            return None
        if shutil.disk_usage(path.parent).free < last[0] * count + MIN_BYTES:
            return None
        token = token or _register(conn)
        if token:
            # A writer could have changed dimensions before token registration.
            latest = conn.execute(
                "SELECT length(vector) FROM keys WHERE vector IS NOT NULL ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            if latest != last:
                return None
            _write(conn, path, token, last[0])
            return _read(path, token)
    except (OSError, sqlite3.OperationalError):
        pass
    return None
