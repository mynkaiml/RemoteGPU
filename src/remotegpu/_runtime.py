"""This self-contained runtime is included in every generated Python script."""

from __future__ import annotations


def _rg_main(call, settings):
    import hashlib
    import json
    import os
    import runpy
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    root = Path.cwd()
    output = root / "remotegpu-result.json"
    os.environ["REMOTEGPU_OUTPUT"] = str(root)
    os.environ["REMOTEGPU_RESULT"] = str(output)
    os.environ["REMOTEGPU_PROVIDER"] = settings["provider"]
    os.environ.pop("REMOTEGPU_CHECKPOINT", None)
    if settings["cpu"]:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if settings["requirements"]:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-input",
                *settings["requirements"],
            ],
            check=True,
        )
    if settings["cuda"]:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Kaggle did not provide CUDA. Check GPU access and quota.")
        print("RemoteGPU:", torch.cuda.get_device_name(0), flush=True)

    resume = settings["resume"]
    if resume:
        if resume["path"]:
            choices = [Path(resume["path"])]
        else:
            choices = Path("/kaggle/input").rglob(resume["name"])
        for candidate in choices:
            if not candidate.is_file():
                continue
            h = hashlib.sha256()
            with candidate.open("rb") as reader:
                for block in iter(lambda: reader.read(1024 * 1024), b""):
                    h.update(block)
            if h.hexdigest() == resume["digest"]:
                os.environ["REMOTEGPU_CHECKPOINT"] = str(candidate)
                break
        else:
            raise RuntimeError("The selected checkpoint was missing or its contents changed.")

    with tempfile.TemporaryDirectory() as folder:
        for name, content in settings["files"].items():
            path = Path(folder) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        sys.path.insert(0, folder)
        if call is not None:
            result = call(*settings["args"], **settings["kwargs"])
        else:
            entry = Path(folder) / settings["entry"]
            sys.argv = [str(entry), *settings["args"]]
            try:
                runpy.run_path(str(entry), run_name="__main__")
            except SystemExit as exc:
                if exc.code not in (None, 0):
                    raise
            result = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
        if output.is_symlink():
            raise ValueError("Result file cannot be a symbolic link.")
        try:
            encoded = json.dumps(result, allow_nan=False)
            if json.loads(encoded) != result:
                raise TypeError("Return JSON types only.")
        except (ValueError, TypeError) as exc:
            raise TypeError(
                "Return JSON values. Save tensors as files and use .item() for scalars."
            ) from exc
        output.write_text(encoded, encoding="utf-8")
