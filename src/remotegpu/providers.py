"""Execution backend contract and registry."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

from .config import Payload


class Provider(Protocol):
    def submit(self, payload: Payload, root: Path) -> str: ...
    def status(self, ref: str, root: Path) -> tuple[str, str]: ...
    def logs(self, ref: str, root: Path) -> str: ...
    def follow(self, ref: str, root: Path) -> Iterator[str]: ...
    def fetch(self, ref: str, destination: Path) -> None: ...


def provider(name: str) -> Provider:
    if name == "kaggle":
        from ._kaggle import KaggleProvider

        return KaggleProvider()
    if name == "local":
        from ._local import LocalProvider

        return LocalProvider()
    raise ValueError(f"Unknown provider {name!r}.")
