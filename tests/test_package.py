import json
import subprocess
import sys
from pathlib import Path

import pytest

from remotegpu import Client, Job, RemoteError, RunConfig, gpu


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REMOTEGPU_HOME", str(tmp_path / "runs"))
    return Client("local")


def script(code):
    file = Path("fit.py")
    file.write_text(code, encoding="utf-8")
    return file


def cli(*args, ok=True):
    proc = subprocess.run(
        [sys.executable, "-m", "remotegpu", *map(str, args)],
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert (proc.returncode == 0) == ok, proc.stderr
    return proc.stdout if ok else proc.stderr


@gpu(provider="local")
def counter(steps):
    import os
    from pathlib import Path

    checkpoint = os.environ.get("REMOTEGPU_CHECKPOINT")
    n = int(Path(checkpoint).read_text()) if checkpoint else 0
    n += steps
    Path("checkpoint.pt").write_text(str(n))
    return n


def test_history_filters_before_limiting_and_refreshing(local, monkeypatch):
    from remotegpu._storage import History

    refs = [f"local-{i:016x}" for i in range(3)]
    for ref in refs:
        directory = local.root / ".state" / ref
        directory.mkdir(parents=True)
        (directory / "state").write_text("COMPLETE", encoding="utf-8")
    with History(local.root).connect() as db:
        db.executemany(
            "INSERT INTO jobs (ref, provider) VALUES (?, ?)",
            [(ref, "local") for ref in refs] + [("remote", "kaggle")],
        )
    refreshed = []
    monkeypatch.setattr(Job, "status", lambda job: refreshed.append(job.ref) or "RUNNING")
    rows = local.history(limit=2, provider="local", refresh=True)
    assert [row["ref"] for row in rows] == refreshed == [refs[2], refs[1]]
    assert local.history(provider="kaggle")[0]["ref"] == "remote"
    assert local.history(limit=1)[0]["ref"] == "remote"
    listed = json.loads(cli("list", "--provider", "local", "--limit", "2", "--json"))
    assert [row["ref"] for row in listed] == [refs[2], refs[1]]


def test_history_empty_or_invalid_provider(local):
    assert local.history(provider="kaggle") == []
    assert json.loads(cli("list", "--provider", "local", "--json")) == []
    with pytest.raises(ValueError, match="provider"):
        local.history(provider="unknown")
    assert "provider" in cli("list", "--provider", "unknown", ok=False)


def test_worker_can_publish_while_windows_reader_holds_state(tmp_path, monkeypatch):
    from remotegpu import _worker

    path = tmp_path / "state"
    path.write_text("RUNNING", encoding="utf-8")
    replace = Path.replace
    attempts = []

    def briefly_locked(src, dst):
        attempts.append(src.read_text(encoding="utf-8"))
        assert dst == path and path.read_text(encoding="utf-8") == "RUNNING"
        if len(attempts) < 3:
            error = PermissionError("status reader still active")
            error.winerror = 5
            raise error
        return replace(src, dst)

    monkeypatch.setattr(Path, "replace", briefly_locked)
    _worker.record(tmp_path, "COMPLETE")
    assert attempts == ["COMPLETE"] * 3
    assert path.read_text(encoding="utf-8") == "COMPLETE"
    assert not (tmp_path / "state.tmp").exists()


def test_worker_propagates_persistent_lock(tmp_path, monkeypatch):
    from remotegpu import _worker

    attempts = []

    def locked(src, dst):
        attempts.append(src)
        error = PermissionError("file in use")
        error.winerror = 32
        raise error

    monkeypatch.setattr(Path, "replace", locked)
    with pytest.raises(PermissionError, match="file in use"):
        _worker.record(tmp_path, "RUNNING")
    assert 1 < len(attempts) <= 8


def test_local_resume_function(local):
    a = counter.submit(10)

    def result(job):
        try:
            return job.result()
        except RemoteError as exc:
            exc.add_note(job.logs())
            raise

    assert result(a) == 10
    b = counter.resume(a.id, 2)
    assert result(Job(b.ref)) == 12
    rows = local.history()
    assert len(rows) == 2 and rows[0]["parent"] == a.ref
    assert a.directory != b.directory and a.result() == 10


def test_script_imports_nested_package_and_args(local):
    pkg = Path("layers")
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from .inner import add")
    (pkg / "inner.py").write_text("def add(x): return x+1")
    entry = script("""import sys,json,os
from layers import add
from pathlib import Path
print("hello")
Path(os.environ["REMOTEGPU_RESULT"]).write_text(json.dumps([add(4),*sys.argv[1:]]))
""")
    job = local.submit(entry, auto_imports=True, args={"lr": 0.1, "shuffle": True, "debug": False})
    assert job.result() == [5, "--lr", "0.1", "--shuffle"]
    assert "hello" in job.logs()
    assert "".join(job.follow()).strip() == "hello"
    export = job.download("backup")
    assert json.loads((export / "remotegpu-result.json").read_text())[0] == 5
    with pytest.raises(FileExistsError):
        job.download("backup")
    with pytest.raises(FileExistsError):
        job.download(job.directory / "oops")


def test_cli_reconnect_between_processes(local):
    entry = script("""import sys, os, json
from pathlib import Path
file=os.environ.get("REMOTEGPU_CHECKPOINT")
n=int(Path(file).read_text()) if file else 0
n+=int(sys.argv[1])
Path("checkpoint.pt").write_text(str(n))
print("training complete")
Path(os.environ["REMOTEGPU_RESULT"]).write_text(json.dumps(n))
""")
    first = json.loads(cli("submit", entry, "--provider", "local", "--json", "--", "2"))
    ref = first["id"]
    assert "training complete" in cli("logs", ref, "-f")
    assert cli("status", ref).strip() == "COMPLETE"
    result = json.loads(cli("resume", ref, entry, "--json", "--wait", "--", "3"))
    assert result["result"] == 5
    assert json.loads(cli("list", "--json"))[0]["parent"] == ref
    assert json.loads(cli("download", result["ref"], "-o", "output", "--json"))["result"] == 5
    assert Path("output/checkpoint.pt").read_text() == "5"


def test_cli_preview_no_side_effects(local):
    entry = script("raise RuntimeError('do not run')")
    result = json.loads(cli("submit", entry, "--preview", "--json", "--", "--epochs", "2"))
    assert result["provider"] == "kaggle" and "do not run" in result["script"]
    assert not Path("runs").exists()


def test_cli_doctor_and_errors(local):
    assert "python" in json.loads(cli("doctor", "--json"))
    assert ".py" in cli("submit", "missing.py", ok=False)
    assert "--confirm" in cli("dataset", "upload", ".", "--license", "CC0-1.0", ok=False)


def test_failed_local_logs_and_resume(local):
    bad = script(
        "from pathlib import Path\nPath('checkpoint.pt').write_text('ok')\nraise ValueError('broken model')"
    )
    dead = local.submit(bad)
    with pytest.raises(RemoteError, match="ERROR"):
        dead.wait()
    assert "broken model" in dead.logs()
    good = script(
        "import os\nfrom pathlib import Path\nassert Path(os.environ['REMOTEGPU_CHECKPOINT']).read_text()=='ok'"
    )
    assert dead.resume(good).result() == {}
    with pytest.raises(ValueError, match="single checkpoint"):
        dead.checkpoint("../oops")


def test_missing_checkpoint(local):
    job = local.submit(script("pass")).wait()
    with pytest.raises(RemoteError, match="Checkpoint"):
        job.resume("fit.py")
    with pytest.raises(ValueError, match="same provider"):
        Client().submit("fit.py", resume_from=job)


def test_validation_before_any_execution(local):
    with pytest.raises(ValueError):
        local.preview(script("pass"), gpu="l4")
    with pytest.raises(TypeError):
        local.preview("fit.py", args="--epochs 5")
    with pytest.raises(ValueError):
        Job("../path")
    with pytest.raises(ValueError):
        local.job("rg_1234567890abcdef_1")


def test_ignores_and_explicit_files(local):
    entry = script("import helper")
    Path("helper.py").write_text("value=42")
    Path("other.py").write_text("invisible='private content'")
    preview = local.preview(entry, auto_imports=True)
    assert "value=42" in preview and "private content" not in preview
    Path(".remotegpuignore").write_text("helper.py\n")
    with pytest.raises(ValueError, match="permitted relative"):
        local.preview(entry, auto_imports=True)
    with pytest.raises(ValueError):
        local.preview(entry, files=["helper.py"])


def test_secret_detection(local):
    entry = script('key="KGAT_' + "f" * 32 + '"')
    with pytest.raises(ValueError, match="credential"):
        local.submit(entry)
    entry = script("pass")
    with pytest.raises(ValueError, match="credential"):
        local.submit(entry, args=["KGRT_" + "b" * 32])


def test_file_size_and_self_import(local):
    with pytest.raises(ValueError, match="500 KB"):
        local.submit(script("#" * 500001))
    with pytest.raises(ValueError, match="own entry"):
        local.preview(script("import fit"), auto_imports=True)


@pytest.mark.parametrize(
    "options",
    [
        {"gpu": "imaginary"},
        {"datasets": ["abc"]},
        {"provider": "fake"},
        {"provider": "local", "datasets": ["person/data"]},
        {"requirements": ["numpy"]},
        {"requirements": ["pkg @ https://example.org/bad"], "internet": True},
        {"requirements": ["--index-url"], "internet": True},
        {"hidden_config": True},
    ],
)
def test_reject_invalid_settings(options):
    with pytest.raises(ValueError):
        RunConfig(**options)


def test_separate_project_history(local):
    entry = script("pass")
    job = local.submit(entry).wait()
    assert Client(root="other").history() == []
    assert local.history()[0]["ref"] == job.ref
    with pytest.raises(RemoteError):
        Job(job.ref, root="other").status()


def test_cli_exit_code_and_json(local):
    assert local.run(script("raise SystemExit(0)")) == {}
    bad = local.submit(script("raise SystemExit(8)"))
    with pytest.raises(RemoteError):
        bad.result()
    assert "SystemExit: 8" in bad.logs()


def test_bundled_demo(local):
    run = json.loads(cli("demo", "--json"))
    assert run["result"] == {"weight": 3.0, "bias": 2.0, "device": "cpu"}
    assert (Path(run["directory"]) / "model.json").exists()
    assert "torch.cuda" in cli("demo", "--kaggle", "--preview")


def test_cpu_choice_and_env(local):
    entry = script("""import json,os
from pathlib import Path
Path(os.environ['REMOTEGPU_RESULT']).write_text(json.dumps(os.environ['CUDA_VISIBLE_DEVICES']))
""")
    assert local.run(entry, gpu="cpu") == ""


def test_changed_checkpoint_raises(local):
    from remotegpu._payload import script_payload
    from remotegpu.jobs import dispatch

    job = counter.submit(5).wait()
    cp = job.checkpoint()
    payload = script_payload(script("pass"), [], RunConfig(provider="local"), cp)
    cp.local_path.write_text("changed")
    child = dispatch(payload)
    with pytest.raises(RemoteError):
        child.result()
    assert "contents changed" in child.logs()


def test_link_rejected(local):
    entry = script("import linked")
    Path("real.py").write_text("n=42")
    try:
        Path("linked.py").symlink_to(Path("real.py"))
    except OSError:
        pytest.skip("Symlink creation unavailable")
    with pytest.raises(ValueError, match="symlinks"):
        local.preview(entry, auto_imports=True)
