from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from remotegpu import RemoteError, Session, connect, interactive
from remotegpu.cli import app

SERVER = "https://example.jupyter-proxy.kaggle.net/k/1/fake/proxy/"
KERNEL = {"name": "python3", "id": "kernel-1", "execution_state": "idle"}


def value(result):
    return {
        "content": {
            "status": "ok",
            "user_expressions": {"value": {"status": "ok", "data": {"text/plain": repr(result)}}},
        }
    }


@pytest.fixture
def wire(monkeypatch):
    import sys

    http = MagicMock(return_value=SimpleNamespace(status_code=200, json=lambda: [KERNEL]))
    monkeypatch.setattr(interactive.requests, "get", http)
    client = MagicMock()
    client.return_value.execute_interactive.side_effect = [value('["Test GPU"]'), value("1.0")]
    monkeypatch.setitem(
        sys.modules, "jupyter_kernel_client", SimpleNamespace(KernelWebSocketClient=client)
    )
    return http, client


def test_proxy_preserved_and_gpu_checked(wire, monkeypatch):
    http, client = wire
    monkeypatch.setattr(interactive, "_prompt", lambda: SERVER + "?token=fake")
    with connect("kaggle") as session:
        assert session.gpu_names == ["Test GPU"]
        assert session.kernel_id == "kernel-1"
        assert "fake" not in repr(session)
        assert not session.closed
    assert session.closed
    assert http.call_args.args[0] == SERVER + "api/kernels"
    assert http.call_args.kwargs["allow_redirects"] is False
    assert (
        client.call_args.kwargs["endpoint"]
        == SERVER.replace("https", "wss") + "api/kernels/kernel-1/channels"
    )
    assert client.return_value.execute_interactive.call_count == 2
    client.return_value.stop_channels.assert_called_once()
    with pytest.raises(RemoteError, match="closed"):
        session.run("x=1")


@pytest.mark.parametrize(
    "address",
    [
        "http://foo.kaggle.net/private",
        "https://evil.invalid/?token=fake",
        "https://foo.kaggle.net.evil.invalid/",
        "https://user@foo.kaggle.net/",
        "https://foo.kaggle.net:8000/",
        "https://localhost:1234",
        SERVER + "?token=first&token=second",
    ],
)
def test_bad_server_rejected_before_network(wire, address):
    with pytest.raises(ValueError) as err:
        connect(url=address)
    assert address not in str(err.value)
    wire[0].assert_not_called()


def test_no_cpu_fallback(wire):
    client = wire[1].return_value
    client.execute_interactive.side_effect = [value("[]")]
    with pytest.raises(RemoteError, match="No CUDA"):
        connect(url=SERVER)
    client.stop_channels.assert_called_once()


def test_no_kernel_created_or_guessed(wire):
    http, client = wire
    http.return_value.json = list
    with pytest.raises(RemoteError, match="No matching"):
        connect(url=SERVER)
    http.return_value.json = lambda: [KERNEL, dict(KERNEL, id="second")]
    with pytest.raises(RemoteError, match="Several"):
        connect(url=SERVER)
    http.return_value.json = lambda: [dict(KERNEL, execution_state="busy")]
    with pytest.raises(RemoteError, match="busy"):
        connect(url=SERVER)
    client.assert_not_called()


def test_select_kernel_by_id(wire):
    http, _ = wire
    http.return_value.json = lambda: [KERNEL, dict(KERNEL, id="second")]
    with connect(url=SERVER, kernel_id="second") as s:
        assert s.kernel_id == "second"


def test_url_does_not_leak_on_error(wire):
    wire[0].side_effect = interactive.requests.ConnectionError(SERVER)
    with pytest.raises(RemoteError) as err:
        connect(url=SERVER)
    assert "fake" not in str(err.value)


def test_files_and_data(wire, capsys):
    ws = wire[1].return_value

    def execute(code, **opts):
        if opts["user_expressions"]:
            return value('{"loss":0.125}')
        assert code == "x=42" and not opts["allow_stdin"] and not opts["store_history"]
        opts["output_hook"](
            {"header": {"msg_type": "stream"}, "content": {"name": "stdout", "text": "first"}}
        )
        return {"content": {"status": "ok"}}

    ws.execute_interactive.side_effect = execute
    Path("fit.py").write_text("x=42")
    with connect(url=SERVER, require_gpu=False) as s:
        s.run_file("fit.py")
        assert s.evaluate("metrics") == {"loss": 0.125}
        assert capsys.readouterr().out == "first"
        with pytest.raises(ValueError, match="credential"):
            s.run(f"print({SERVER!r})")
        Path(".remotegpuignore").write_text("fit.py")
        with pytest.raises(ValueError, match="permitted"):
            s.run_file("fit.py")
        assert ws.execute_interactive.call_count == 2


def test_remote_error_keeps_session():
    ws = MagicMock()
    ws.execute_interactive.side_effect = [
        {"content": {"status": "error", "ename": "ValueError", "evalue": "bad input"}},
        value("42"),
    ]
    with Session(ws, "kernel", 10) as s:
        with pytest.raises(RemoteError, match="bad input"):
            s.run("raise ValueError('bad input')")
        assert s.evaluate("6*7") == 42


def test_timeout_disconnects_without_replay():
    ws = MagicMock()
    ws.execute_interactive.side_effect = TimeoutError(SERVER)
    s = Session(ws, "kernel", 10)
    with pytest.raises(RemoteError, match="Timed out") as err:
        s.run("train()")
    assert s.closed and "fake" not in str(err.value)
    ws.execute_interactive.assert_called_once()


def test_prompt_cli(wire, monkeypatch):
    monkeypatch.setattr(interactive, "_prompt", lambda: SERVER)
    ws = wire[1].return_value
    ws.execute_interactive.side_effect = [
        value('["Test GPU"]'),
        value("1.0"),
        {"content": {"status": "ok"}},
    ]
    result = CliRunner().invoke(app, ["connect", "kaggle"], input="n = 3\n:quit\n")
    assert result.exit_code == 0, result.output
    assert "Test GPU" in result.output and "fake" not in result.output
    assert ws.execute_interactive.call_args.args[0] == "n = 3"
    ws.stop_channels.assert_called_once()
