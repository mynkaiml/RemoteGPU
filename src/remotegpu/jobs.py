"""Versioned run handles, waiting, log streams and artifact delivery."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from ._storage import History, job_id
from .config import Checkpoint, Payload, RemoteError
from .providers import provider

REMOTE_REF = re.compile(r"[A-Za-z0-9_-]+/remotegpu-[a-f0-9]{16}/[1-9][0-9]*")
LOCAL_REF = re.compile(r"local-[a-f0-9]{16}")
ACTIVE = {"RUNNING", "QUEUED", "NEW_SCRIPT", "CANCEL_REQUESTED"}


def read_result(folder):
    path = folder / "remotegpu-result.json"
    if path.is_symlink():
        raise RemoteError("Unexpected link in result path.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise RemoteError(f"Missing or unreadable result in {folder}. Check logs.") from exc


def dispatch(payload: Payload, root=None):
    history = History(root)
    with history.connect():
        pass
    ref = provider(payload.settings.provider).submit(payload, history.root)
    job = Job(ref, root=history.root)
    try:
        history.add(ref, payload, "QUEUED")
    except Exception as exc:
        raise RemoteError(
            f"Job already submitted. Keep {ref} and repair the local history. Do not resubmit."
        ) from exc
    return job


class Job:
    """Reconnect with a versioned job.ref or an ID recorded in the local history."""

    def __init__(self, ref: str, *, root=None):
        self.history = History(root)
        if re.fullmatch(r"rg_[a-f0-9]{16}_[1-9][0-9]*", ref):
            stored = self.history.get(ref)
            if not stored:
                raise ValueError(f"Unknown job ID {ref}. Supply the full Kaggle reference.")
            ref = stored["ref"]
        if not (REMOTE_REF.fullmatch(ref) or LOCAL_REF.fullmatch(ref)):
            raise ValueError("Expected a versioned RemoteGPU reference or a local job ID.")
        self.ref = ref
        self.id = job_id(ref)
        self.provider = "local" if ref.startswith("local-") else "kaggle"
        self._backend = provider(self.provider)

    def __repr__(self):
        return f"Job({self.ref!r})"

    @property
    def directory(self) -> Path:
        return self.history.root / self.ref.replace("/", "_")

    def _poll(self):
        state, message = self._backend.status(self.ref, self.history.root)
        self.history.update(self.ref, state)
        return state, message

    def status(self) -> str:
        return self._poll()[0]

    def logs(self) -> str:
        return self._backend.logs(self.ref, self.history.root)

    def follow(self):
        """Yield chunks of log text as the backend provides them."""
        return self._backend.follow(self.ref, self.history.root)

    def wait(self, *, timeout=3600, poll=None, on_status=None):
        if poll is None:
            poll = 0.1 if self.provider == "local" else 15
        if not math.isfinite(timeout) or timeout < 0 or not math.isfinite(poll) or poll <= 0:
            raise ValueError("Use a finite nonnegative timeout and positive poll interval.")
        deadline = time.monotonic() + timeout
        last = None
        while True:
            state, message = self._poll()
            if on_status and last != state:
                on_status(state)
            last = state
            if state == "COMPLETE":
                return self
            if state not in ACTIVE:
                raise RemoteError(f"{self.ref} {state}: {message or 'check logs'}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Stopped waiting. Reconnect with Job({self.ref!r}).result().")
            time.sleep(min(remaining, poll))

    def result(self, *, timeout=3600, poll=None, on_status=None):
        """Wait for completion and return the JSON output, caching the full artifact set."""
        out = self.directory
        if out.is_symlink():
            raise RemoteError("Unexpected symbolic link in run destination.")
        if self.provider == "kaggle" and out.exists():
            return read_result(out)
        self.wait(timeout=timeout, poll=poll, on_status=on_status)
        if self.provider == "local":
            return read_result(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            staging = Path(tmp) / "output"
            staging.mkdir()
            self._backend.fetch(self.ref, staging)
            if any(p.is_symlink() for p in staging.rglob("*")):
                raise RemoteError("Unexpected link in downloaded artifacts.")
            result = read_result(staging)
            try:
                staging.rename(out)
            except OSError:
                if out.exists() and not out.is_symlink():
                    return read_result(out)
                raise
            return result

    def download(self, destination=None, **options) -> Path:
        """Get all files. An explicit destination must be a new directory."""
        self.result(**options)
        if destination is None:
            return self.directory
        dst = Path(destination).expanduser().absolute()
        if (
            dst.exists()
            or dst.is_symlink()
            or dst.resolve().is_relative_to(self.directory.resolve())
        ):
            raise FileExistsError("Choose a new output directory outside the job directory.")
        if any(p.is_symlink() for p in self.directory.rglob("*")):
            raise RemoteError("Export refused because the artifacts contain a symlink.")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dst.parent) as tmp:
            path = Path(tmp) / "export"
            shutil.copytree(self.directory, path)
            path.rename(dst)
        return dst

    def checkpoint(self, name="checkpoint.pt") -> Checkpoint:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
            raise ValueError("Choose a single checkpoint filename in the run output.")
        if self.provider == "local":
            if self.status() in ACTIVE:
                raise RemoteError("Wait until the local worker stops before resuming.")
        else:
            self.result()
        file = self.directory / name
        if (
            not file.is_file()
            or file.is_symlink()
            or file.resolve().parent != self.directory.resolve()
        ):
            raise RemoteError(f"Checkpoint {name!r} not found as a regular output file.")
        with file.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        return Checkpoint(self.ref, name, digest, file if self.provider == "local" else None)

    def resume(self, script, *, checkpoint="checkpoint.pt", **options):
        """Start a new script run with a verified checkpoint from this job."""
        from .client import Client

        return Client(self.provider, root=self.history.root).submit(
            script, resume_from=self, checkpoint=checkpoint, **options
        )
