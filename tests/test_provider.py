import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from remotegpu import Client, Job, RemoteError, _kaggle, datasets


@pytest.fixture
def sdk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REMOTEGPU_HOME", str(tmp_path / "runs"))
    api = Mock()
    api.get_config_value.return_value = "mira"
    api.kernels_push.return_value = SimpleNamespace(
        error="", version_number=1, invalid_dataset_sources=[], invalid_kernel_sources=[]
    )
    monkeypatch.setattr(_kaggle, "_client", lambda: api)
    Path("train.py").write_text("print('demo')")
    return api


def test_typed_quota(sdk):
    sdk.quota_view.return_value = SimpleNamespace(
        gpu_quota=SimpleNamespace(
            total_time_allowed=timedelta(hours=10), time_used=timedelta(minutes=90)
        ),
        tpu_quota=None,
        quota_refresh_time=None,
    )
    assert Client().quota()["gpu"]["remaining_hours"] == 8.5


def test_follow_logs(sdk):
    sdk.kernels_logs_stream.return_value = iter(
        [{"data": "hello"}, {"data": ""}, {"data": " world"}]
    )
    job = Client().submit("train.py")
    assert "".join(job.follow()) == "hello world"
    sdk.kernels_logs_stream.assert_called_once_with(job.ref)
    assert Job(job.id).ref == job.ref


@pytest.mark.parametrize(
    ("gpu", "accelerator"),
    [("auto", "NvidiaTeslaT4"), ("t4x2", "NvidiaTeslaT4"), ("l4", "NvidiaL4"), ("cpu", None)],
)
def test_kaggle_metadata(sdk, gpu, accelerator):
    receipt = sdk.kernels_push.return_value

    def push(folder, acc):
        md = json.loads((Path(folder) / "kernel-metadata.json").read_text())
        assert md.get("machine_shape") == acc == accelerator
        assert md["enable_gpu"] == bool(accelerator)
        assert md["is_private"] and not md["enable_internet"]
        return receipt

    sdk.kernels_push.side_effect = push
    Client(gpu=gpu).submit("train.py")


def test_remote_resume_and_status(sdk):
    parent = Client().submit("train.py")
    sdk.kernels_status.return_value = SimpleNamespace(
        status=SimpleNamespace(name="COMPLETE"), failure_message=""
    )

    def output(ref, path, quiet):
        Path(path, "remotegpu-result.json").write_text("{}")
        Path(path, "checkpoint.pt").write_bytes(b"previous output")

    sdk.kernels_output.side_effect = output
    old = sdk.kernels_push.return_value

    def submit(folder, acc):
        md = json.loads(Path(folder, "kernel-metadata.json").read_text())
        assert md["kernel_sources"] == [parent.ref.rsplit("/", 1)[0]]
        assert parent.checkpoint().digest in Path(folder, "train.py").read_text()
        return old

    sdk.kernels_push.side_effect = submit
    child = parent.resume("train.py")
    assert child.id != parent.id
    assert child.history.get(child.ref)["parent"] == parent.ref
    sdk.kernels_output.assert_called_once()


def test_retry_transient_read_only(sdk, monkeypatch):
    monkeypatch.setattr(_kaggle.time, "sleep", lambda n: None)
    sdk.kernels_logs.side_effect = [TimeoutError, ConnectionError, "saved"]
    job = Client().submit("train.py")
    assert job.logs() == "saved"
    assert sdk.kernels_logs.call_count == 3
    sdk.kernels_push.assert_called_once()


def test_failed_fetch_cleanup(sdk):
    job = Client().submit("train.py")
    sdk.kernels_status.return_value = SimpleNamespace(
        status=SimpleNamespace(name="COMPLETE"), failure_message=""
    )
    sdk.kernels_output.side_effect = ConnectionError
    with pytest.raises(ConnectionError):
        job.result()
    assert not job.directory.exists()


def test_upload_private_cache(sdk):
    folder = Path("data")
    (folder / "train").mkdir(parents=True)
    (folder / "train" / "points.csv").write_text("x,y\n1,2")
    for name in (".env", "kaggle.json", "credentials.csv", "password.pem", "secret.txt", "skip.py"):
        (folder / name).write_text("ignored")
    (folder / ".remotegpuignore").write_text("secret.txt")
    assert datasets.preview(folder) == ["train/points.csv"]

    def create(path, public, quiet, convert_to_csv):
        assert not public and quiet and not convert_to_csv
        with ZipFile(Path(path, "data.zip")) as z:
            assert z.namelist() == ["train/points.csv"]
        metadata = json.loads(Path(path, "dataset-metadata.json").read_text())
        assert metadata["licenses"] == [{"name": "CC0-1.0"}]
        return SimpleNamespace(status="ok", error="")

    sdk.dataset_create_new.side_effect = create
    sdk.dataset_status.return_value = json.dumps({"current_version_number": 1, "status": "ready"})
    first = Client().upload_dataset(folder, license_name="CC0-1.0")
    assert Client().upload_dataset(folder, license_name="CC0-1.0") == first
    sdk.dataset_create_new.assert_called_once()
    (folder / "train" / "points.csv").write_text("x,y\n1,3")
    assert Client().upload_dataset(folder, license_name="CC0-1.0") != first
    sdk.dataset_status.return_value = json.dumps({"current_version_number": 2, "status": "ready"})
    with pytest.raises(RemoteError, match="changed"):
        Client().upload_dataset(folder, license_name="CC0-1.0")


def test_no_data(sdk):
    with pytest.raises(ValueError, match="No supported"):
        datasets.preview(".")
    sdk.dataset_create_new.assert_not_called()
