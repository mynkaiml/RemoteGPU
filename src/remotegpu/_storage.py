"""One project-local history database. Job arguments and credentials stay out of it."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path


def root_dir(root=None) -> Path:
    return Path(root or os.environ.get("REMOTEGPU_HOME") or "remotegpu-runs").expanduser().resolve()


def job_id(ref: str) -> str:
    if ref.startswith("local-"):
        return ref
    return "rg_" + ref.split("/")[1].removeprefix("remotegpu-") + "_" + ref.split("/")[2]


class History:
    def __init__(self, root=None):
        self.root = root_dir(root)
        self.path = self.root / ".state" / "history.sqlite3"

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                ref TEXT PRIMARY KEY, id TEXT UNIQUE, name TEXT, provider TEXT,
                state TEXT, created TEXT, parent TEXT, gpu TEXT, fingerprint TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS uploads (
                slug TEXT PRIMARY KEY, digest TEXT NOT NULL)""")
            yield db

    def add(self, ref, payload, state):
        from hashlib import sha256

        with self.connect() as db:
            db.execute(
                "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    ref,
                    job_id(ref),
                    payload.name,
                    payload.settings.provider,
                    state,
                    datetime.now(UTC).isoformat(timespec="seconds"),
                    payload.checkpoint.parent if payload.checkpoint else None,
                    payload.settings.accelerator or payload.settings.gpu,
                    sha256(payload.source.encode()).hexdigest(),
                ),
            )

    def update(self, ref, state):
        with self.connect() as db:
            db.execute("UPDATE jobs SET state=? WHERE ref=?", (state, ref))

    def get(self, key):
        with self.connect() as db:
            r = db.execute("SELECT * FROM jobs WHERE id=? OR ref=?", (key, key)).fetchone()
            return dict(r) if r else None

    def recent(self, limit=25, provider=None):
        if not 1 <= limit <= 10000:
            raise ValueError("Choose a limit between 1 and 10000.")
        if provider is not None and provider not in ("local", "kaggle"):
            raise ValueError(f"unknown provider {provider!r}: choose local or kaggle.")
        with self.connect() as db:
            if provider is None:
                rows = db.execute("SELECT * FROM jobs ORDER BY rowid DESC LIMIT ?", (limit,))
            else:
                rows = db.execute(
                    "SELECT * FROM jobs WHERE provider=? ORDER BY rowid DESC LIMIT ?",
                    (provider, limit),
                )
            return [dict(r) for r in rows]

    def uploaded(self, slug):
        with self.connect() as db:
            row = db.execute("SELECT digest FROM uploads WHERE slug=?", (slug,)).fetchone()
            return row[0] if row else None

    def save_upload(self, slug, digest):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO uploads VALUES (?,?)", (slug, digest))
