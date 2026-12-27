"""Public script API."""

from __future__ import annotations

from ._payload import script_payload
from ._storage import History
from .config import RunConfig
from .jobs import Job, dispatch


class Client:
    """Submit Python files using the same providers as the decorator and CLI."""

    def __init__(self, provider="kaggle", *, root=None, **defaults):
        self.root = History(root).root
        self.defaults = {"provider": provider, **defaults}
        RunConfig(**self.defaults)

    def _prepare(
        self, script, *, args=None, resume_from=None, checkpoint="checkpoint.pt", **options
    ):
        cfg = RunConfig(**{**self.defaults, **options})
        previous = None
        if resume_from is not None:
            parent = self.job(resume_from) if isinstance(resume_from, str) else resume_from
            if parent.provider != cfg.provider:
                raise ValueError("Checkpoint and new job must use the same provider.")
            previous = parent.checkpoint(checkpoint)
        return script_payload(script, args, cfg, previous)

    def preview(self, script, **options) -> str:
        """Inspect the exact generated script without starting a job."""
        return self._prepare(script, **options).source

    def submit(self, script, **options) -> Job:
        return dispatch(self._prepare(script, **options), self.root)

    def run(self, script, *, timeout=3600, poll=None, **options):
        return self.submit(script, **options).result(timeout=timeout, poll=poll)

    def job(self, ref) -> Job:
        return Job(ref, root=self.root)

    def history(self, limit=25, *, refresh=False, provider=None):
        rows = History(self.root).recent(limit, provider=provider)
        for record in rows:
            if refresh or record["provider"] == "local":
                record["state"] = self.job(record["ref"]).status()
        return rows

    def quota(self):
        if self.defaults["provider"] != "kaggle":
            raise ValueError("Only Kaggle provides accelerator quotas.")
        from ._kaggle import quota

        return quota()

    def upload_dataset(self, folder, *, license_name, name="training-data"):
        if self.defaults["provider"] != "kaggle":
            raise ValueError("Uploads require the Kaggle provider.")
        from .datasets import upload

        return upload(folder, license_name=license_name, name=name, root=self.root)
