"""Local worker process. The parent may exit while this program continues."""

import os
import runpy
import sys
import time
import traceback
from pathlib import Path


def record(folder, state):
    tmp = folder / "state.tmp"
    tmp.write_text(state, encoding="utf-8")
    # Windows can deny a rename while a polling process has the destination open.
    # Keep the old state readable and retry only the atomic rename, never the job.
    for attempt in range(6):
        try:
            tmp.replace(folder / "state")
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 5:
                raise
            time.sleep(0.01 * 2**attempt)


def main():
    work = Path(sys.argv[1]).resolve()
    result_path = Path.cwd() / "remotegpu-result.json"
    script = work / "train.py"
    try:
        record(work, "RUNNING")
        sys.argv = [str(script)]
        runpy.run_path(str(script), run_name="__main__")
        if not result_path.is_file():
            raise RuntimeError("The worker exited without a result.")
        record(work, "COMPLETE")
    except (Exception, KeyboardInterrupt, SystemExit):  # noqa: BLE001 - boundary of isolated worker
        traceback.print_exc()
        record(work, "ERROR")
        return 1
    finally:
        script.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    os.environ["PYTHONUNBUFFERED"] = "1"
    sys.exit(main())
