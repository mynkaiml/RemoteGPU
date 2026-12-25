"""RemoteGPU terminal interface."""

from __future__ import annotations

import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from . import Client, Job, RemoteError, __version__, _kaggle, datasets
from ._storage import root_dir

app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Run Python training scripts locally or in a private Kaggle job.",
)
data = typer.Typer(no_args_is_help=True, help="Preview and upload private training datasets.")
app.add_typer(data, name="dataset")

Json = Annotated[bool, typer.Option("--json", help="Machine-readable output.")]
Args = Annotated[list[str] | None, typer.Argument(help="Script arguments after --")]
Files = Annotated[
    list[str] | None,
    typer.Option(
        "--file", help="Include a Python module relative to the script. Repeat for multiple files."
    ),
]
Datasets = Annotated[
    list[str] | None,
    typer.Option("--dataset", help="Attach a Kaggle dataset by owner/slug. Repeatable."),
]
Requirements = Annotated[
    list[str] | None,
    typer.Option("--require", help="Install a package on Kaggle. Requires --internet."),
]
Discover = Annotated[
    bool,
    typer.Option("--auto-imports", help="Include local modules found by static import analysis."),
]
Gpu = Annotated[
    str, typer.Option("--gpu", help="auto, t4x2, l4 or cpu. Local supports auto and cpu.")
]


def emit(value):
    typer.echo(json.dumps(value, ensure_ascii=True, allow_nan=False))


def _version(value):
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def group(
    version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True)] = False,
):
    """Manage training runs from this project. Use REMOTEGPU_HOME to share a run directory."""


@app.command(name="connect")
def attach(
    provider: str = typer.Argument("kaggle"),
    kernel_id: str | None = None,
):
    """Run single lines or :run FILE.py on an existing Kaggle GPU kernel."""
    from .interactive import connect

    with connect(provider, kernel_id=kernel_id) as session:
        typer.echo("CUDA verified on " + ", ".join(session.gpu_names))
        typer.echo("Enter Python, :run train.py or :quit. Code executes in the selected notebook.")
        try:
            while True:
                try:
                    line = input("gpu> ").strip()
                except EOFError:
                    break
                if line == ":quit":
                    break
                if not line:
                    continue
                try:
                    if line.startswith(":run "):
                        session.run_file(line[5:].strip())
                    else:
                        session.run(line)
                except (RemoteError, ValueError, OSError) as exc:
                    if session.closed:
                        raise
                    typer.echo(str(exc), err=True)
        finally:
            typer.echo("Disconnecting. End the session on Kaggle to stop using GPU quota.")


@app.command()
def demo(
    kaggle: bool = typer.Option(
        False, "--kaggle", help="Submit one private Kaggle GPU job using your quota."
    ),
    preview: bool = False,
    as_json: Json = False,
):
    """Learn y = 3x + 2. Runs offline by default."""
    from ._demo import fit
    from ._function import gpu

    train = gpu(fit, provider="kaggle" if kaggle else "local")
    if preview:
        script = train.preview()
        if as_json:
            emit({"script": script})
        else:
            typer.echo(script)
        return
    job = train.submit()
    typer.echo(f"Job  {job.ref}", err=as_json)
    result = job.result(on_status=None if as_json else typer.echo)
    if as_json:
        emit({"ref": job.ref, "result": result, "directory": str(job.directory)})
    else:
        typer.echo(f"Learned y = {result['weight']}x + {result['bias']} on {result['device']}")
        typer.echo(f"Model  {job.directory / 'model.json'}")


@app.command()
def doctor(as_json: Json = False):
    """Check the installation without contacting Kaggle or reading credentials."""
    result = {
        "python": sys.version.split()[0],
        "remotegpu": __version__,
        "kaggle": version("kaggle"),
        "run_directory": str(root_dir()),
    }
    if as_json:
        emit(result)
    else:
        for label, value in result.items():
            typer.echo(f"{label:<16} {value}")


@app.command()
def auth(provider: str = typer.Argument("kaggle")):
    """Open the official Kaggle login flow. Credentials stay with Kaggle's CLI."""
    if provider != "kaggle":
        raise ValueError("Use remotegpu auth kaggle.")
    result = subprocess.run([sys.executable, "-m", "kaggle", "auth", "login"], check=False)
    if result.returncode:
        raise typer.Exit(code=result.returncode)


@app.command()
def quota(as_json: Json = False):
    """Show the signed-in account's weekly accelerator hours."""
    result = Client().quota()
    if as_json:
        emit(result)
        return
    for name in ("gpu", "tpu"):
        if name in result:
            r = result[name]
            typer.echo(
                f"{name.upper()}   {r['remaining_hours']:.2f} h remaining of {r['total_hours']:.2f} h"
            )
    typer.echo(f"Refresh  {result['refresh_at'] or 'unavailable'}")


def _run(
    script,
    args,
    provider,
    gpu,
    dataset,
    file,
    auto_imports,
    require,
    internet,
    preview,
    wait,
    timeout,
    as_json,
    parent=None,
    checkpoint="checkpoint.pt",
):
    client = Client(
        provider,
        gpu=gpu,
        datasets=dataset or (),
        files=file or (),
        auto_imports=auto_imports,
        requirements=require or (),
        internet=internet,
    )
    opts = {"args": args or [], "resume_from": parent, "checkpoint": checkpoint}
    if preview:
        code = client.preview(script, **opts)
        if as_json:
            emit({"script": code, "provider": provider, "datasets": dataset or []})
        else:
            typer.echo(code)
        return
    job = client.submit(script, **opts)
    info = {"id": job.id, "ref": job.ref, "provider": job.provider, "directory": str(job.directory)}
    if not as_json:
        typer.echo(f"Job  {job.id}\nRef  {job.ref}")
    if wait:
        if as_json:
            typer.echo(f"Waiting for {job.ref}", err=True)
        info["result"] = job.result(timeout=timeout, on_status=None if as_json else typer.echo)
        if not as_json:
            emit(info["result"])
            typer.echo(f"Files  {job.directory}")
    elif not as_json:
        typer.echo(f"Next  remotegpu status {job.id}")
    if as_json:
        emit(info)


@app.command()
def submit(
    script: Path,
    args: Args = None,
    provider: str = "kaggle",
    gpu: Gpu = "auto",
    dataset: Datasets = None,
    file: Files = None,
    auto_imports: Discover = False,
    require: Requirements = None,
    internet: bool = False,
    preview: bool = False,
    wait: bool = False,
    timeout: float = typer.Option(3600, min=0),
    as_json: Json = False,
):
    """Run a .py file. Use --preview to inspect the script before any submission."""
    _run(
        script,
        args,
        provider,
        gpu,
        dataset,
        file,
        auto_imports,
        require,
        internet,
        preview,
        wait,
        timeout,
        as_json,
    )


@app.command()
def resume(
    ref: str,
    script: Path,
    args: Args = None,
    checkpoint: str = "checkpoint.pt",
    gpu: Gpu = "auto",
    dataset: Datasets = None,
    file: Files = None,
    auto_imports: Discover = False,
    require: Requirements = None,
    internet: bool = False,
    preview: bool = False,
    wait: bool = False,
    timeout: float = typer.Option(3600, min=0),
    as_json: Json = False,
):
    """Submit a new job with REMOTEGPU_CHECKPOINT pointing to a verified previous output."""
    job = Job(ref)
    _run(
        script,
        args,
        job.provider,
        gpu,
        dataset,
        file,
        auto_imports,
        require,
        internet,
        preview,
        wait,
        timeout,
        as_json,
        job,
        checkpoint,
    )


@app.command(name="list")
def history(
    limit: int = typer.Option(25, min=1, max=10000), refresh: bool = False, as_json: Json = False
):
    """Show job history. Only --refresh contacts Kaggle."""
    rows = Client().history(limit, refresh=refresh)
    if as_json:
        emit(rows)
        return
    if not rows:
        typer.echo("No jobs in this run directory.")
        return
    table = Table(show_lines=False)
    for col in ("Job", "Name", "Provider", "State", "Created UTC"):
        table.add_column(col, overflow="fold")
    for row in rows:
        table.add_row(
            row["id"],
            row["name"],
            row["provider"],
            row["state"],
            row["created"][:16].replace("T", " "),
        )
    Console(markup=False, highlight=False).print(table)


@app.command()
def status(ref: str, as_json: Json = False):
    """Get one job's current state."""
    job = Job(ref)
    state = job.status()
    if as_json:
        emit({"ref": job.ref, "id": job.id, "status": state})
    else:
        typer.echo(state)


@app.command()
def logs(ref: str, follow: bool = typer.Option(False, "--follow", "-f")):
    """Read saved logs or follow a live session."""
    job = Job(ref)
    if follow:
        for chunk in job.follow():
            typer.echo(chunk, nl=False)
    else:
        typer.echo(job.logs())


@app.command()
def download(
    ref: str,
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    timeout: float = typer.Option(3600, min=0),
    as_json: Json = False,
):
    """Wait for completion. Export to a new directory if -o is given."""
    job = Job(ref)
    directory = job.download(output, timeout=timeout)
    if as_json:
        emit({"directory": str(directory), "result": job.result()})
    else:
        typer.echo(str(directory))


@data.command("preview")
def dataset_preview(folder: Path, as_json: Json = False):
    """List eligible data files without uploading them."""
    paths = datasets.preview(folder)
    if as_json:
        emit(paths)
    else:
        typer.echo("\n".join(paths))


@data.command("upload")
def dataset_upload(
    folder: Path,
    license_name: str = typer.Option(..., "--license"),
    name: str = "training-data",
    confirm: bool = False,
):
    """Upload data privately. Review dataset preview and pass --confirm to proceed."""
    if not confirm:
        raise ValueError(
            "Review remotegpu dataset preview FOLDER first, then add --confirm to upload privately."
        )
    typer.echo(Client().upload_dataset(folder, name=name, license_name=license_name))


@data.command("status")
def dataset_status(ref: str):
    """Check whether an uploaded Kaggle dataset is ready."""
    typer.echo(_kaggle._client().dataset_status(ref))


def main():
    try:
        app()
    except (RemoteError, ValueError, TypeError, SyntaxError, OSError) as exc:
        typer.echo(f"RemoteGPU: {exc}", err=True)
        raise SystemExit(1) from None
    except Exception as exc:  # noqa: BLE001 - avoid exposing provider URLs and tokens
        typer.echo(
            f"RemoteGPU: {type(exc).__name__}. Check connectivity, permissions and job status before retrying.",
            err=True,
        )
        raise SystemExit(1) from None
