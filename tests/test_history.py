"""History provider filtering: SQL-side filter before the limit."""

import pytest
from typer.testing import CliRunner

from remotegpu._storage import History
from remotegpu.cli import app
from remotegpu.client import Client


class FakePayload:
    def __init__(self, name, provider):
        self.name = name
        self.settings = type(
            "Settings",
            (),
            {"provider": provider, "accelerator": None, "gpu": None},
        )()
        self.checkpoint = None
        self.source = f"print({name!r})"


def seed_history(root):
    history = History(root)
    history.add("u/remotegpu-0000000000000001/1", FakePayload("one", "kaggle"), "queued")
    history.add("local-0000000000000002", FakePayload("two", "local"), "succeeded")
    history.add("u/remotegpu-0000000000000003/3", FakePayload("three", "kaggle"), "queued")
    history.add("local-0000000000000004", FakePayload("four", "local"), "succeeded")
    return history


def test_recent_filters_in_sql_before_limit(tmp_path):
    history = seed_history(tmp_path)
    rows = history.recent(limit=2, provider="local")
    assert [row["name"] for row in rows] == ["four", "two"]
    rows = history.recent(limit=2)
    assert [row["name"] for row in rows] == ["four", "three"]


def test_recent_rejects_unknown_provider(tmp_path):
    history = seed_history(tmp_path)
    with pytest.raises(ValueError, match="unknown"):
        history.recent(provider="nope")
    with pytest.raises(ValueError, match="unknown"):
        history.recent(provider="local' OR '1'='1")


def test_client_history_local_only_never_touches_kaggle(tmp_path, monkeypatch):
    seed_history(tmp_path)
    calls = []

    def fake_status(self):
        calls.append(self.ref)
        return "succeeded"

    from remotegpu.jobs import Job

    monkeypatch.setattr(Job, "status", fake_status)
    rows = Client(root=tmp_path).history(limit=2, provider="local")
    assert [row["name"] for row in rows] == ["four", "two"]
    assert calls == ["local-0000000000000004", "local-0000000000000002"]


def test_cli_list_provider_filter_and_empty(tmp_path, monkeypatch):
    from remotegpu.jobs import Job

    monkeypatch.setattr(Job, "status", lambda self: "succeeded")
    monkeypatch.setenv("REMOTEGPU_HOME", str(tmp_path))
    seed_history(tmp_path)
    runner = CliRunner()
    result = runner.invoke(app, ["list", "--provider", "local", "--limit", "2", "--json"])
    assert result.exit_code == 0, result.output
    import json

    rows = json.loads(result.output)
    assert [row["name"] for row in rows] == ["four", "two"]

    from remotegpu.jobs import Job

    monkeypatch.setattr(Job, "status", lambda self: "succeeded")
    empty = History(tmp_path / "empty")
    empty.connect().__enter__().close()
    monkeypatch.setenv("REMOTEGPU_HOME", str(tmp_path / "empty"))
    result = runner.invoke(app, ["list", "--provider", "local", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == []


def test_cli_list_rejects_unknown_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("REMOTEGPU_HOME", str(tmp_path))
    result = CliRunner().invoke(app, ["list", "--provider", "nope"])
    assert result.exit_code != 0
