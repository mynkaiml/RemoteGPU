"""Explicit private uploads of selected training data with a local fingerprint cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from . import _kaggle
from ._files import excluded, ignore_spec
from ._storage import History
from .config import RemoteError

_DATA_TYPES = {
    ".csv",
    ".tsv",
    ".parquet",
    ".jsonl",
    ".ndjson",
    ".txt",
    ".npy",
    ".npz",
    ".feather",
    ".avro",
    ".arrow",
    ".h5",
    ".hdf5",
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".gif",
    ".wav",
    ".flac",
    ".mp3",
    ".mp4",
    ".tif",
    ".tiff",
    ".safetensors",
}


def preview(folder):
    """List relative files eligible for upload. No network activity."""
    folder = Path(folder).expanduser()
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Choose an existing data directory without symlinks.")
    folder = folder.resolve()
    spec = ignore_spec(folder)
    files = []
    for parent, dirs, names in os.walk(folder, followlinks=False):
        base = Path(parent)
        dirs[:] = [
            d
            for d in dirs
            if not (base / d).is_symlink() and not excluded((base / d).relative_to(folder), spec)
        ]
        for name in names:
            path = base / name
            rel = path.relative_to(folder)
            if excluded(rel, spec) or path.suffix.lower() not in _DATA_TYPES:
                continue
            if path.resolve() != path or not path.is_file() or "\\" in rel.as_posix():
                raise ValueError(f"Unsupported dataset path {rel}.")
            files.append(rel.as_posix())
    if not files:
        raise ValueError("No supported data files. Check data types and .remotegpuignore.")
    return sorted(files)


def _archive(folder, files, destination):
    fingerprint = hashlib.sha256()
    with ZipFile(destination, "w", compression=ZIP_DEFLATED, compresslevel=2) as archive:
        for name in files:
            source = folder / name
            if source.resolve() != source:
                raise ValueError("Dataset changed during staging.")
            file_hash = hashlib.sha256()
            with source.open("rb") as reader, archive.open(name, "w", force_zip64=True) as writer:
                for chunk in iter(lambda: reader.read(1024 * 1024), b""):
                    file_hash.update(chunk)
                    writer.write(chunk)
            fingerprint.update(name.encode() + b"\x00" + file_hash.digest())
    return fingerprint.hexdigest()


def upload(folder, *, license_name, name="training-data", root=None):
    """Stage one private dataset and reuse its slug on later identical uploads."""
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or not 3 <= len(name) <= 30:
        raise ValueError("Dataset name must be a 3–30 character lowercase slug.")
    if not re.fullmatch("[a-zA-Z0-9.%-]+", license_name):
        raise ValueError("Specify the Kaggle license identifier for this dataset.")
    files = preview(folder)
    history = History(root)
    api = _kaggle._client()
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        digest = _archive(Path(folder).resolve(), files, path / "data.zip")
        tag = hashlib.sha256((digest + ":" + license_name).encode()).hexdigest()[:12]
        slug = name + "-" + tag
        ref = api.get_config_value("username") + "/" + slug
        if history.uploaded(ref) == digest:
            status = json.loads(api.dataset_status(ref, format="json"))
            if status.get("current_version_number") != 1 or status.get("status") in {
                "error",
                "failed",
            }:
                raise RemoteError(
                    f"Cached dataset {ref} changed or failed. Review it on Kaggle first."
                )
            return ref
        data = {
            "id": ref,
            "title": slug.replace("-", " ").title(),
            "licenses": [{"name": license_name}],
        }
        (path / "dataset-metadata.json").write_text(json.dumps(data), encoding="utf-8")
        try:
            receipt = api.dataset_create_new(tmp, public=False, quiet=True, convert_to_csv=False)
        except Exception as exc:
            raise RemoteError(f"Check {ref} before retrying the upload.") from exc
        if receipt.error or str(receipt.status).lower() == "error":
            raise RemoteError(f"Upload failed for {ref}: {receipt.error or 'see Kaggle'}")
        history.save_upload(ref, digest)
        return ref
