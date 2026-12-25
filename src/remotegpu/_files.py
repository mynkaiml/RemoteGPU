"""Explicit source bundles and optional static discovery of local modules."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from pathspec import GitIgnoreSpec

MAX_SOURCE = 500_000
_DENY = {
    "node_modules",
    "venv",
    "__pycache__",
    "remotegpu-runs",
    "kaggle.json",
    "credentials.json",
    "credentials",
    "secrets.json",
    "access_token",
    "id_rsa",
    "id_ed25519",
    "secrets.toml",
    "credentials.csv",
    "passwords.txt",
    "password.txt",
    "secrets.txt",
    "credentials.txt",
    "tokens.txt",
    "token.txt",
}
_SECRET = re.compile(
    r"(?i:https?://[a-z0-9.-]*jupyter[a-z0-9.-]*\.kaggle\.(?:net|com)/|https?://[^\s]+[?&]token=)|"
    r"KGAT_[0-9a-fA-F]{32}|KGRT_[0-9a-fA-F]{32}|-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[a-zA-Z0-9]{30,}|github_pat_[a-zA-Z0-9_]{30,}"
)


def ignore_spec(root):
    path = root / ".remotegpuignore"
    if path.is_symlink():
        raise ValueError("The ignore file must be a regular file.")
    return GitIgnoreSpec.from_lines(
        path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    )


def excluded(path, spec):
    return (
        any(p.startswith(".") or p.lower() in _DENY for p in path.parts)
        or path.suffix.lower() in {".pem", ".key", ".p12", ".pfx", ".kdbx"}
        or spec.match_file(path.as_posix())
    )


def ensure_clean(source):
    if _SECRET.search(source):
        raise ValueError(
            "A likely credential or private key was detected. Remove it from the payload."
        )


def read_source(root, path, spec):
    if (
        path.is_absolute()
        or path.anchor
        or path.suffix != ".py"
        or not path.stem.isidentifier()
        or not all(p.isidentifier() for p in path.parts[:-1])
        or excluded(path, spec)
    ):
        raise ValueError(f"Expected a permitted relative Python module path, got {path!s}.")
    real = root / path
    if real.resolve() != real or not real.is_file():
        raise ValueError(f"Expected an existing Python file without symlinks: {path!s}.")
    if real.stat().st_size > MAX_SOURCE:
        raise ValueError("Source is too large. Put large data in a dataset.")
    src = real.read_text(encoding="utf-8-sig")
    ensure_clean(src)
    compile(src, str(path), "exec")
    return src


def _imports(src, root, here):
    for node in ast.walk(ast.parse(src)):
        names = []
        if isinstance(node, ast.Import):
            names = [x.name.split(".") for x in node.names]
        elif isinstance(node, ast.ImportFrom):
            prefix = []
            if node.level:
                if node.level > len(here.parts):
                    raise ValueError(
                        "An import escapes the project. Use an absolute package import."
                    )
                prefix = list(here.parts[: len(here.parts) - node.level + 1])
            module = prefix + (node.module.split(".") if node.module else [])
            names = [module] + [module + [x.name] for x in node.names if x.name != "*"]
        for parts in names:
            for i in range(1, len(parts) + 1):
                target = Path(*parts[:i])
                init = target / "__init__.py"
                if (root / init).is_file():
                    yield init
                elif (root / target.with_suffix(".py")).is_file():
                    yield target.with_suffix(".py")
                    break


def helpers(entry, source, settings):
    root = entry.parent
    spec = ignore_spec(root)
    if excluded(Path(entry.name), spec):
        raise ValueError("The entry file is excluded by the upload policy or .remotegpuignore.")
    ensure_clean(source)
    pending = [Path(p) for p in settings.files]
    if settings.auto_imports:
        pending.extend(_imports(source, root, Path()))
    collected = {}
    size = len(source.encode())
    while pending:
        path = pending.pop()
        key = path.as_posix()
        if key in collected:
            continue
        if root / path == entry:
            raise ValueError(
                "The bundle imports its own entry file. Move helpers to a separate module."
            )
        src = read_source(root, path, spec)
        size += len(src.encode())
        if size > MAX_SOURCE:
            raise ValueError("Source bundle exceeds 500 KB. Use a dataset for large files.")
        collected[key] = src
        if settings.auto_imports:
            pending.extend(_imports(src, root, path.parent))
    return dict(sorted(collected.items()))
