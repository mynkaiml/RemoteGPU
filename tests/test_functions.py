import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from remotegpu import Job, RemoteError, _kaggle, gpu


@gpu
def echo(value):
    return value


@gpu(files=["helper.py"], datasets=["user/training-data"])
def fit(epochs=1):
    from pathlib import Path

    from helper import double

    Path("saved.txt").write_text("checkpoint", encoding="utf-8")
    return {"steps": double(epochs)}


@gpu
def captures_global():
    return fit(epochs=3)


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = Mock()
    client.get_config_value.return_value = "alice"
    client.kernels_push.return_value = SimpleNamespace(
        error="", invalid_dataset_sources=[], version_number=3
    )
    client.kernels_status.return_value = state("COMPLETE")
    client.kernels_logs.return_value = "Epoch 1"
    monkeypatch.setattr(_kaggle, "_client", lambda: client)
    return client


def state(name):
    return SimpleNamespace(status=SimpleNamespace(name=name), failure_message="")


def download(ref, path, quiet):
    assert ref.endswith("/3")
    (Path(path) / "remotegpu-result.json").write_text('{"steps": 20}', encoding="utf-8")
    (Path(path) / "model.pt").write_bytes(b"fixture")


def test_local_helper_and_artifact(api):
    assert fit.local(epochs=2) == {"steps": 4}
    assert len(list(Path("remotegpu-runs").glob("*/saved.txt"))) == 1
    api.kernels_push.assert_not_called()


def test_json_string_kept_as_data(api):
    value = "emoji 🎓\ntriple quotes ''' and backslash \\ "
    assert echo.local(value) == value
    api.kernels_push.assert_not_called()


def test_preview_minimal(api, monkeypatch):
    monkeypatch.setenv("KAGGLE_API_TOKEN", "DO_NOT_EMBED")
    script = fit.preview(4)
    assert "def double" in script and "torch.cuda.is_available()" in script
    assert "DO_NOT_EMBED" not in script and "captures_global" not in script
    assert "@gpu" not in script
    assert not api.mock_calls


@pytest.mark.parametrize("input_", [object(), {1: 2}, float("nan"), ("a", "b")])
def test_bad_json_rejected_before_submit(api, input_):
    with pytest.raises(TypeError, match="JSON"):
        echo(input_)
    assert not api.mock_calls


def test_bad_signature_and_global(api):
    with pytest.raises(TypeError):
        echo()
    with pytest.raises(ValueError, match="fit"):
        captures_global.preview()
    assert not api.mock_calls


@pytest.mark.parametrize("file", ["../escape.py", "/path/a.py", ".env", "data.txt", "bad-name.py"])
def test_no_path_escape(file):
    with pytest.raises(ValueError):
        gpu(files=[file])(echo.__wrapped__).preview("abc")


def test_remote_roundtrip(api):
    receipt = api.kernels_push.return_value

    def push(folder, acc):
        path = Path(folder)
        assert {f.name for f in path.iterdir()} == {"train.py", "kernel-metadata.json"}
        metadata = json.loads((path / "kernel-metadata.json").read_text())
        assert metadata["is_private"] and not metadata["enable_internet"]
        assert metadata["dataset_sources"] == ["user/training-data"]
        assert metadata["machine_shape"] == acc == "NvidiaTeslaT4"
        assert (path / "train.py").read_text(encoding="utf-8") == fit.preview(10)
        return receipt

    api.kernels_push.side_effect = push
    api.kernels_output.side_effect = download
    job = fit.submit(10)
    assert job.ref.endswith("/3")
    assert job.status() == "COMPLETE" and job.logs() == "Epoch 1"
    assert Job(job.ref).result() == {"steps": 20}
    assert job.result() == {"steps": 20}
    assert (job.directory / "model.pt").is_file()
    api.kernels_output.assert_called_once()
    api.kernels_logs.assert_called_once_with(job.ref)
    api.kernels_status.assert_called_with(job.ref)


def test_blocking_call(api, monkeypatch):
    api.kernels_output.side_effect = download
    api.kernels_status.side_effect = [state(s) for s in ["QUEUED", "RUNNING", "COMPLETE"]]
    monkeypatch.setattr(_kaggle.time, "sleep", lambda seconds: None)
    assert fit(10) == {"steps": 20}
    api.kernels_push.assert_called_once()


@pytest.mark.parametrize("failure", ["ERROR", "CANCEL_ACKNOWLEDGED"])
def test_failed_job(api, failure):
    api.kernels_status.return_value = state(failure)
    with pytest.raises(RemoteError, match=failure):
        echo("ok")
    api.kernels_output.assert_not_called()


def test_poll_timeout(api):
    api.kernels_status.return_value = state("RUNNING")
    job = echo.submit("test")
    with pytest.raises(TimeoutError, match=job.ref):
        job.result(timeout=0)
    api.kernels_push.assert_called_once()


def test_no_partial_cache(api):
    job = fit.submit()
    with pytest.raises(RemoteError, match="Missing"):
        job.result()
    assert not job.directory.exists()
    api.kernels_output.side_effect = download
    assert job.result() == {"steps": 20}


def test_no_duplicate_on_network_failure(api):
    api.kernels_push.side_effect = ConnectionError("offline")
    with pytest.raises(RemoteError, match="before retrying"):
        fit.submit()
    api.kernels_push.assert_called_once()


def test_unpinned_ref_rejected(api):
    api.kernels_push.return_value.version_number = None
    with pytest.raises(RemoteError, match="version"):
        fit.submit()
    with pytest.raises(ValueError):
        Job("alice/remotegpu-1234567890abcdef")


def test_invalid_dataset(api):
    api.kernels_push.return_value.invalid_dataset_sources = ["user/training-data"]
    with pytest.raises(RemoteError, match="datasets"):
        fit.submit()
    with pytest.raises(ValueError, match="owner"):
        gpu(datasets=["unknown"])(fit.__wrapped__)
