"""Official Kaggle SDK adapter. No authentication happens at import time."""

from __future__ import annotations

import io
import json
import time
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from requests.exceptions import ConnectionError as NetworkError
from requests.exceptions import Timeout as NetworkTimeout

from .config import RemoteError


@lru_cache(maxsize=1)
def _client():
    try:
        with redirect_stdout(io.StringIO()):
            import kaggle

            api = kaggle.api
            if not api.get_config_value("username"):
                api.authenticate()
    except (SystemExit, Exception) as exc:
        raise RemoteError(
            "Unable to sign in. Run remotegpu auth kaggle and check your connection."
        ) from exc
    if not api.get_config_value("username"):
        raise RemoteError("No Kaggle account found. Run remotegpu auth kaggle.")
    return api


def quota():
    response = _client().quota_view()
    result = {}
    for kind, stats in (("gpu", response.gpu_quota), ("tpu", response.tpu_quota)):
        if stats is not None:
            used = stats.time_used.total_seconds() / 3600
            total = stats.total_time_allowed.total_seconds() / 3600
            result[kind] = {
                "used_hours": used,
                "total_hours": total,
                "remaining_hours": max(0, total - used),
            }
    when = response.quota_refresh_time
    result["refresh_at"] = when.isoformat() if when else None
    return result


def metadata(payload, owner, run_id):
    cfg = payload.settings
    data = {
        "id": f"{owner}/remotegpu-{run_id}",
        "title": f"RemoteGPU {run_id}",
        "code_file": "train.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": bool(cfg.accelerator),
        "enable_internet": cfg.internet,
        "dataset_sources": list(cfg.datasets),
        "kernel_sources": [payload.checkpoint.parent.rsplit("/", 1)[0]]
        if payload.checkpoint
        else [],
    }
    if cfg.accelerator:
        data["machine_shape"] = cfg.accelerator
    return data


def _read(call, ref):
    for retry in range(3):
        try:
            return call(ref)
        except Exception as exc:
            code = getattr(getattr(exc, "response", None), "status_code", None)
            if code in {401, 403}:
                raise RemoteError(
                    f"Kaggle denied access to {ref}. Check your account and permissions."
                ) from exc
            if retry == 2 or (
                code not in {429, 500, 502, 503, 504}
                and not isinstance(
                    exc, (ConnectionError, TimeoutError, NetworkError, NetworkTimeout)
                )
            ):
                raise RemoteError(
                    f"Could not read {ref} from Kaggle ({type(exc).__name__})."
                ) from exc
            time.sleep(1 + retry)


class KaggleProvider:
    def submit(self, payload, root):
        api = _client()
        md = metadata(payload, api.get_config_value("username"), uuid4().hex[:16])
        handle = md["id"]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "train.py").write_text(payload.source, encoding="utf-8")
            (folder / "kernel-metadata.json").write_text(json.dumps(md), encoding="utf-8")
            try:
                receipt = api.kernels_push(tmp, acc=payload.settings.accelerator)
            except Exception as exc:
                raise RemoteError(
                    f"Submission failed ({type(exc).__name__}). Check Kaggle for {handle} before retrying."
                ) from exc
        if receipt is None:
            raise RemoteError(f"Missing receipt. Check {handle} before retrying.")
        if receipt.error:
            raise RemoteError(f"Kaggle rejected {handle}: {receipt.error}")
        if receipt.invalid_dataset_sources:
            raise RemoteError(
                f"Check {handle}. Kaggle rejected datasets: {receipt.invalid_dataset_sources}"
            )
        if getattr(receipt, "invalid_kernel_sources", None):
            raise RemoteError(f"Check {handle}. Kaggle rejected the parent run.")
        if not receipt.version_number:
            raise RemoteError(f"Missing version. Check {handle} on Kaggle before resubmitting.")
        return f"{handle}/{receipt.version_number}"

    def status(self, ref, root):
        response = _read(_client().kernels_status, ref)
        return response.status.name, response.failure_message or ""

    def logs(self, ref, root):
        return _read(_client().kernels_logs, ref)

    def follow(self, ref, root):
        for event in _client().kernels_logs_stream(ref):
            if event.get("data"):
                yield event["data"]

    def fetch(self, ref, destination):
        _client().kernels_output(ref, path=str(destination), quiet=True)
