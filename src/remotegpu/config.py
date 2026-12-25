"""Validated run settings shared by the Python API and CLI."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from packaging.requirements import Requirement
from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class RemoteError(RuntimeError):
    """The submitted work could not be completed or retrieved."""


class RunConfig(BaseModel):
    """One job's settings. Source paths are relative to its entry file."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    provider: Literal["kaggle", "local"] = "kaggle"
    gpu: Literal["auto", "cpu", "t4x2", "l4"] = "auto"
    datasets: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    auto_imports: bool = False
    internet: bool = False
    requirements: tuple[str, ...] = ()

    @field_validator("datasets")
    @classmethod
    def check_sources(cls, sources):
        for source in sources:
            if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", source):
                raise ValueError("Kaggle datasets use owner/slug.")
        return tuple(dict.fromkeys(sources))

    @field_validator("requirements")
    @classmethod
    def dependencies(cls, requirements):
        for item in requirements:
            req = Requirement(item)
            if req.url or req.marker or not item.strip() or "\n" in item:
                raise ValueError(
                    "Use package names and optional versions, without URLs or markers."
                )
        return requirements

    @model_validator(mode="after")
    def check_provider(self):
        if self.provider == "local" and self.gpu not in {"auto", "cpu"}:
            raise ValueError("Local jobs accept auto or cpu. Use Kaggle to request a remote GPU.")
        if self.provider == "local" and (self.internet or self.requirements or self.datasets):
            raise ValueError("Dataset mounts, --internet and --require are Kaggle-only settings.")
        if self.requirements and not self.internet:
            raise ValueError("Installing remote dependencies requires internet=True or --internet.")
        return self

    @property
    def accelerator(self) -> str | None:
        if self.provider == "local" or self.gpu == "cpu":
            return None
        return "NvidiaL4" if self.gpu == "l4" else "NvidiaTeslaT4"


@dataclass(frozen=True)
class Checkpoint:
    parent: str
    name: str
    digest: str
    local_path: Path | None = None


@dataclass(frozen=True)
class Payload:
    source: str
    name: str
    settings: RunConfig
    checkpoint: Checkpoint | None = None
