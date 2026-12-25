"""Function calls execute a complete training loop at the selected provider."""

from __future__ import annotations

from functools import update_wrapper

from ._payload import function_payload
from .config import RunConfig
from .jobs import Job, dispatch


class GPUFunction:
    def __init__(self, fn, config, root=None):
        self.fn = fn
        self.config = config
        self.root = root
        update_wrapper(self, fn, updated=())

    def preview(self, *args, **kwargs) -> str:
        """Review actual source, imports and inputs before submission."""
        return function_payload(self.fn, args, kwargs, self.config).source

    def submit(self, *args, **kwargs) -> Job:
        return dispatch(function_payload(self.fn, args, kwargs, self.config), self.root)

    def resume(self, job, *args, checkpoint="checkpoint.pt", **kwargs) -> Job:
        """Start a fresh job. The function reads REMOTEGPU_CHECKPOINT when resuming."""
        if isinstance(job, str):
            job = Job(job, root=self.root)
        if job.provider != self.config.provider:
            raise ValueError("Checkpoint and function must use the same provider.")
        restore = job.checkpoint(checkpoint)
        return dispatch(function_payload(self.fn, args, kwargs, self.config, restore), self.root)

    def local(self, *args, **kwargs):
        """Test the same function in a separate local Python process."""
        cfg = RunConfig(
            provider="local",
            files=self.config.files,
            auto_imports=self.config.auto_imports,
            gpu="cpu" if self.config.gpu == "cpu" else "auto",
        )
        job = dispatch(function_payload(self.fn, args, kwargs, cfg), self.root)
        for chunk in job.follow():
            print(chunk, end="", flush=True)
        return job.result()

    def __call__(self, *args, **kwargs):
        return self.submit(*args, **kwargs).result()


def gpu(
    fn=None,
    *,
    datasets=(),
    files=(),
    provider="kaggle",
    gpu="auto",
    auto_imports=False,
    requirements=(),
    internet=False,
    root=None,
):
    """Decorate one module-level function. Nothing runs until it is called."""

    def wrap(function):
        config = RunConfig(
            provider=provider,
            datasets=datasets,
            files=files,
            gpu=gpu,
            auto_imports=auto_imports,
            requirements=requirements,
            internet=internet,
        )
        return GPUFunction(function, config, root)

    return wrap if fn is None else wrap(fn)
