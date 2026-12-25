"""Run jobs in a separate process with durable logs and completion state."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from .config import RemoteError

_workers = {}


class LocalProvider:
    def submit(self, payload, root):
        ref = "local-" + uuid4().hex[:16]
        work = root / ".state" / ref
        work.mkdir(parents=True, mode=0o700)
        out = root / ref
        out.mkdir(mode=0o700)
        (work / "state").write_text("QUEUED", encoding="utf-8")
        (work / "train.py").write_text(payload.source, encoding="utf-8")
        options = (
            {"start_new_session": True}
            if os.name != "nt"
            else {
                "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            }
        )
        try:
            with (work / "log.txt").open("wb") as log:
                cmd = [
                    sys.executable,
                    "-I",
                    "-u",
                    "-X",
                    "utf8",
                    str(Path(__file__).with_name("_worker.py")),
                    str(work),
                ]
                proc = subprocess.Popen(
                    cmd,
                    cwd=out,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    **options,
                )
        except OSError:
            (work / "train.py").unlink(missing_ok=True)
            raise
        _workers[str(work)] = proc
        (work / "pid").write_text(str(proc.pid), encoding="ascii")
        return ref

    def status(self, ref, root):
        work = root / ".state" / ref
        path = work / "state"
        if not path.is_file():
            raise RemoteError(f"Local job {ref} was not found in {root}.")
        worker = _workers.get(str(work))
        ended = worker is not None and worker.poll() is not None
        if ended:
            _workers.pop(str(work), None)
        state = path.read_text(encoding="utf-8")
        if state not in {"RUNNING", "QUEUED"} and worker is not None and not ended:
            # The worker writes its final state immediately before exiting.
            try:
                worker.wait(timeout=0.3)
                _workers.pop(str(work), None)
            except subprocess.TimeoutExpired:
                pass
        if state in {"RUNNING", "QUEUED"}:
            if ended:
                return "ERROR", "Worker exited before writing its final state."
            if worker is None and os.name == "posix" and (work / "pid").exists():
                try:
                    os.kill(int((work / "pid").read_text()), 0)
                except ProcessLookupError:
                    return "ERROR", "Worker stopped before completing."
                except PermissionError:
                    pass
        return state, f"See remotegpu logs {ref}" if state == "ERROR" else ""

    def logs(self, ref, root):
        return (root / ".state" / ref / "log.txt").read_text(encoding="utf-8", errors="replace")

    def follow(self, ref, root):
        with (root / ".state" / ref / "log.txt").open(encoding="utf-8", errors="replace") as stream:
            while True:
                chunk = stream.read()
                if chunk:
                    yield chunk
                if self.status(ref, root)[0] not in {"QUEUED", "RUNNING"}:
                    yield stream.read()
                    return
                time.sleep(0.15)

    def fetch(self, ref, destination):
        raise RemoteError("Local results are already in the job directory.")
