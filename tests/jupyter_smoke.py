"""Optional test using a disposable loopback Jupyter server. Never contacts Kaggle."""

import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import requests

from remotegpu import RemoteError, connect


@contextmanager
def server(folder):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    token = secrets.token_hex(24)
    prefix = "/test/proxy/"
    base = f"http://127.0.0.1:{port}{prefix}"
    headers = {"Authorization": f"token {token}"}
    env = dict(
        os.environ, JUPYTER_TOKEN=token, JUPYTER_CONFIG_DIR=folder, JUPYTER_RUNTIME_DIR=folder
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "jupyter_server",
            "--no-browser",
            "--ServerApp.ip=127.0.0.1",
            f"--ServerApp.port={port}",
            "--ServerApp.port_retries=0",
            f"--ServerApp.base_url={prefix}",
        ],
        cwd=folder,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(120):
            if process.poll() is not None:
                raise RuntimeError("The loopback server stopped early.")
            try:
                if requests.get(base + "api/kernels", headers=headers, timeout=2).ok:
                    break
            except requests.ConnectionError:
                pass
            time.sleep(0.25)
        else:
            raise TimeoutError("The loopback server never became ready.")
        # Only this fixture creates a kernel. The library may only attach to it.
        response = requests.post(
            base + "api/kernels", json={"name": "python3"}, headers=headers, timeout=30
        )
        response.raise_for_status()
        yield base + "?token=" + token, response.json()["id"]
    finally:
        process.terminate()
        try:
            process.wait(15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    with tempfile.TemporaryDirectory() as tmp, server(tmp) as (url, kid):
        with connect("local", url=url, require_gpu=False, timeout=30) as first:
            assert kid == first.kernel_id
            first.run("import os\nx = 41\nprint('First cell')")
            assert first.evaluate("x+1") == 42
            assert first.evaluate("os.getpid()") != os.getpid()
            script = Path(tmp) / "step.py"
            script.write_text("x += 1\nprint(x)", encoding="utf-8")
            first.run_file(script)
            assert first.evaluate("dict(x=x,names=['héllø',None])") == {
                "x": 42,
                "names": ["héllø", None],
            }
            try:
                first.run("1 / 0")
            except RemoteError as exc:
                assert "ZeroDivisionError" in str(exc)
            else:
                raise AssertionError("A remote exception was lost.")
        with connect("local", url=url, kernel_id=kid, require_gpu=False, timeout=30) as second:
            assert second.evaluate("x") == 42
            print("Reconnected to the same live Python namespace.")


if __name__ == "__main__":
    main()
