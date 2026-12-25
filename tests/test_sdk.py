"""Exercise the installed Kaggle client, replacing its network transport."""

from unittest.mock import MagicMock

import pytest

from remotegpu import _kaggle, gpu


@gpu
def run(value):
    return value


def test_real_sdk_request(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))
    for key in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "KAGGLE_USERNAME"):
        monkeypatch.delenv(key, raising=False)
    kaggle = pytest.importorskip("kaggle")
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelSessionStatusResponse,
        ApiSaveKernelResponse,
    )
    from kagglesdk.kernels.types.kernels_enums import KernelWorkerStatus

    api = kaggle.KaggleApi()
    api.config_values = {"username": "alice"}
    client = MagicMock()
    remote = client.__enter__.return_value.kernels.kernels_api_client
    receipt = ApiSaveKernelResponse()
    receipt.version_number = 2
    remote.save_kernel.return_value = receipt
    status = ApiGetKernelSessionStatusResponse()
    status.status = KernelWorkerStatus.RUNNING
    remote.get_kernel_session_status.return_value = status
    monkeypatch.setattr(api, "build_kaggle_client", lambda: client)
    monkeypatch.setattr(_kaggle, "_client", lambda: api)
    job = run.submit(2)
    req = remote.save_kernel.call_args.args[0]
    assert req.is_private and req.enable_gpu and not req.enable_internet
    assert req.machine_shape == "NvidiaTeslaT4"
    assert req.text == run.preview(2)
    assert job.ref == req.slug + "/2"
    assert job.status() == "RUNNING"
    assert remote.get_kernel_session_status.call_args.args[0].version_label


def test_real_sdk_offline_round_trip(tmp_path, monkeypatch):
    """Run the exact script sent to the SDK on CPU, with no connection to Kaggle."""
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    from remotegpu import Client

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))
    for key in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "KAGGLE_USERNAME"):
        monkeypatch.delenv(key, raising=False)
    kaggle = pytest.importorskip("kaggle")
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelSessionStatusResponse,
        ApiSaveKernelResponse,
    )
    from kagglesdk.kernels.types.kernels_enums import KernelWorkerStatus

    api = kaggle.KaggleApi()
    api.config_values = {"username": "tester"}
    client = MagicMock()
    remote = client.__enter__.return_value.kernels.kernels_api_client
    remote_dir = tmp_path / "standin"
    remote_dir.mkdir()

    def execute(request):
        assert request.is_private and not request.enable_gpu and not request.enable_internet
        program = tmp_path / "generated.py"
        program.write_text(request.text, encoding="utf-8")
        subprocess.run([sys.executable, "-I", str(program)], cwd=remote_dir, check=True, timeout=15)
        reply = ApiSaveKernelResponse()
        reply.version_number = 1
        return reply

    remote.save_kernel.side_effect = execute
    status = ApiGetKernelSessionStatusResponse()
    status.status = KernelWorkerStatus.COMPLETE
    remote.get_kernel_session_status.return_value = status

    def deliver(ref, path, quiet):
        assert ref.endswith("/1")
        shutil.copytree(remote_dir, path, dirs_exist_ok=True)

    monkeypatch.setattr(api, "kernels_output", deliver)
    monkeypatch.setattr(api, "build_kaggle_client", lambda: client)
    monkeypatch.setattr(_kaggle, "_client", lambda: api)
    Path("helper.py").write_text("def f(x): return x*2")
    Path("job.py").write_text("""import os,json,sys
from helper import f
from pathlib import Path
Path(os.environ['REMOTEGPU_RESULT']).write_text(json.dumps(f(int(sys.argv[1]))))
Path('example.bin').write_bytes(b'saved')
""")
    job = Client(gpu="cpu").submit("job.py", auto_imports=True, args=["21"])
    assert job.result() == 42
    assert (job.directory / "example.bin").read_bytes() == b"saved"
    remote.save_kernel.assert_called_once()
