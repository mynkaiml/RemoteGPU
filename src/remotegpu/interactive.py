"""Attach to an existing Jupyter kernel without starting a Kaggle job."""

from __future__ import annotations

import ast
import getpass
import json
import logging
import math
import re
import sys
import warnings
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import requests

from ._files import MAX_SOURCE, ensure_clean, excluded, ignore_spec
from .config import RemoteError


def _address(url: str, provider: str) -> tuple[str, str | None]:
    """Keep Kaggle's proxy prefix intact and separate the optional Jupyter token."""
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname or ""
        if provider == "kaggle":
            allowed = (
                parts.scheme == "https"
                and host.endswith((".kaggle.net", ".kaggle.com"))
                and parts.port in (None, 443)
            )
        else:
            allowed = parts.scheme in ("http", "https") and host in ("127.0.0.1", "localhost")
        query = parse_qs(parts.query, keep_blank_values=True)
        if (
            not allowed
            or parts.username is not None
            or parts.fragment
            or "\\" in url
            or any(c.isspace() for c in url.strip())
            or set(query) - {"token"}
            or len(query.get("token", [])) > 1
        ):
            raise ValueError
        token = query.get("token", [None])[0] or None
        return parts._replace(query="", fragment="").geturl().rstrip("/"), token
    except (ValueError, AttributeError, TypeError):
        raise ValueError(
            "Use the private HTTPS VS Code Compatible URL from Kaggle Jupyter Server."
            if provider == "kaggle"
            else "Use a localhost or 127.0.0.1 Jupyter server URL."
        ) from None


def _prompt():
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            return getpass.getpass("Private Jupyter server URL (hidden): ")
        except (getpass.GetPassWarning, EOFError, OSError):
            raise RemoteError(
                "A hidden prompt requires a terminal. Run this in VS Code Terminal."
            ) from None


def _select(models, kernel_id):
    candidates = [
        obj
        for obj in models
        if isinstance(obj, dict)
        and str(obj.get("name", "")).lower().startswith("python")
        and isinstance(obj.get("id"), str)
        and re.fullmatch(r"[a-zA-Z0-9_-]+", obj["id"])
        and (kernel_id is None or obj.get("id") == kernel_id)
    ]
    if not candidates:
        raise RemoteError("No matching Python kernel. Run one cell in the target notebook first.")
    if len(candidates) != 1:
        raise RemoteError(
            "Several Python kernels are running. Pass kernel_id= for the intended kernel "
            "or close unused kernels first."
        )
    if candidates[0].get("execution_state") == "busy":
        raise RemoteError("The selected kernel is busy. Wait for its current cell to finish.")
    return candidates[0]["id"]


def _attach(base, token, kernel_id):
    try:
        from jupyter_kernel_client import KernelWebSocketClient
    except ImportError:
        raise RemoteError(
            'Install the interactive extra with python -m pip install ".[interactive]" '
            "from the RemoteGPU project folder."
        ) from None

    headers = {"Authorization": f"token {token}"} if token else {}
    try:
        response = requests.get(
            base + "/api/kernels", headers=headers, timeout=20, allow_redirects=False
        )
        if response.status_code != 200:
            raise RemoteError(
                f"Jupyter returned HTTP {response.status_code}. Check the active session "
                "and copy a fresh VS Code Compatible URL."
            )
        models = response.json()
        if not isinstance(models, list):
            raise TypeError
    except (requests.RequestException, ValueError, TypeError):
        raise RemoteError(
            "Cannot list Jupyter kernels. Check the connection and server URL."
        ) from None

    selected = _select(models, kernel_id)
    # Disable verbose client diagnostics that can include the private proxy path.
    logger = logging.getLogger("remotegpu.session")
    logger.disabled = True
    endpoint = base.replace("http", "ws", 1) + f"/api/kernels/{selected}/channels"
    ws = KernelWebSocketClient(endpoint=endpoint, token=token, timeout=20, log=logger)
    try:
        ws.start_channels(stdin=False)
        if not ws.connection_ready.is_set():
            raise TimeoutError
        ws.wait_for_ready(timeout=20)
    except BaseException as exc:
        ws.stop_channels()
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise RemoteError(
            "Jupyter connection failed. Check the server URL and kernel state."
        ) from None
    return ws, selected


def _output(message):
    kind, data = message["header"]["msg_type"], message["content"]
    if kind == "stream":
        stream = sys.stderr if data.get("name") == "stderr" else sys.stdout
        print(data["text"], file=stream, end="", flush=True)
    elif kind in {"display_data", "execute_result"} and "text/plain" in data["data"]:
        print(data["data"]["text/plain"], flush=True)


def _check(reply):
    if reply.get("status") != "ok":
        name = reply.get("ename", "Execution failed")
        raise RemoteError(f"{name}: {reply.get('evalue', 'Check the notebook.')}") from None


class Session:
    """A live connection to one Python namespace. Closing detaches the client."""

    def __init__(self, connection, kernel_id, timeout):
        self._ws = connection
        self.kernel_id = kernel_id
        self.timeout = timeout
        self.gpu_names = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @property
    def closed(self):
        return self._ws is None

    def close(self):
        """Disconnect without terminating the user's notebook or stopping quota usage."""
        if self._ws is not None:
            ws, self._ws = self._ws, None
            ws.stop_channels()

    def _execute(self, code, expressions=None):
        if self._ws is None:
            raise RemoteError("This session is closed. Connect again.")
        try:
            msg = self._ws.execute_interactive(
                code,
                allow_stdin=False,
                store_history=False,
                timeout=self.timeout,
                user_expressions=expressions,
                output_hook=_output,
            )
        except Exception as exc:  # noqa: BLE001 - never expose the private server address
            self.close()
            reason = "Timed out" if isinstance(exc, TimeoutError) else "Connection failed"
            raise RemoteError(
                f"{reason}. Code may still be running. Check Kaggle before retrying."
            ) from None
        reply = msg["content"]
        _check(reply)
        return reply

    def run(self, code: str) -> None:
        """Execute one cell and stream text output. Variables stay in the remote kernel."""
        if not code.strip() or len(code.encode()) > MAX_SOURCE:
            raise ValueError("Send a nonempty cell of at most 500 KB.")
        ensure_clean(code)
        self._execute(code)

    def run_file(self, script: str | Path) -> None:
        """Execute the contents of a single reviewed .py file as a notebook cell."""
        path = Path(script).expanduser().absolute()
        if (
            path.suffix != ".py"
            or not path.is_file()
            or path.resolve() != path
            or excluded(Path(path.name), ignore_spec(path.parent))
            or path.stat().st_size > MAX_SOURCE
        ):
            raise ValueError("Select a permitted, regular .py file of at most 500 KB.")
        self.run(path.read_text(encoding="utf-8-sig"))

    def evaluate(self, expression: str):
        """Evaluate a remote Python expression and return a small JSON value."""
        ensure_clean(expression)
        if len(expression.encode()) > MAX_SOURCE:
            raise ValueError("Expression exceeds 500 KB.")
        ast.parse(expression, mode="eval")
        expr = f"__import__('json').dumps(({expression}), allow_nan=False)"
        result = self._execute("pass", {"value": expr})["user_expressions"]["value"]
        _check(result)
        try:
            text = result["data"]["text/plain"]
            if len(text) > 100_000:
                raise ValueError
            return json.loads(ast.literal_eval(text))
        except (KeyError, TypeError, SyntaxError, ValueError, RecursionError):
            raise RemoteError(
                "Expected a small JSON value. Save large results on the server."
            ) from None


def connect(
    provider="kaggle", *, url=None, kernel_id=None, require_gpu=True, timeout=3600
) -> Session:
    """Attach to a running Kaggle kernel. Use provider='local' for loopback tests."""
    if provider not in {"kaggle", "local"}:
        raise ValueError("Choose kaggle or local.")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Use a positive, finite timeout in seconds.")
    base, token = _address(_prompt() if url is None else url, provider)
    ws, selected = _attach(base, token, kernel_id)
    session = Session(ws, selected, timeout)
    try:
        if require_gpu:
            session.gpu_names = session.evaluate(
                "[__import__('torch').cuda.get_device_name(i) "
                "for i in range(__import__('torch').cuda.device_count())]"
            )
            if not session.gpu_names:
                raise RemoteError(
                    "No CUDA device found. Enable a GPU and restart the Kaggle session."
                )
            if session.evaluate("__import__('torch').ones(1, device='cuda').item()") != 1:
                raise RemoteError("CUDA tensor verification failed.")
        return session
    except BaseException:
        session.close()
        raise
