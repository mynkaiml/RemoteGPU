# RemoteGPU SDK and CLI guide

Run one Python function or an entire training script in a private Kaggle job. Keep experiment control in your usual editor and get metrics, model weights and logs back on your laptop.

**0.2.0b1 · Python 3.11+ · MIT · Independent community project**

The local runner, checkpoint restore and Kaggle request generation have been tested. Live Kaggle GPU execution and private uploads still need testing under an authorized account. GPU allocation depends on your account, quota and availability.

## Install and try it

Inside the project folder, use a Python 3.11+ virtual environment.

```console
python -m pip install .
remotegpu doctor
remotegpu demo
```

For a downloaded wheel, replace the install line with `python -m pip install ./remotegpu-0.2.0b1-py3-none-any.whl`. If your shell cannot find the command, use `python -m remotegpu` in its place.

The offline demo learns **y = 3x + 2** from five examples and saves the parameters to a local model.json. It needs neither GPU access nor PyTorch. To try the same task on Kaggle, review the generated code and log in with Kaggle's browser flow.

```console
remotegpu demo --kaggle --preview
remotegpu auth kaggle
remotegpu quota
remotegpu demo --kaggle
```

Only the last line starts a new job. It consumes Kaggle quota. The GPU demo trains with PyTorch and reports the device name. No ChatGPT plugin is required.

## Decorate a function

Save this in a Python file. The preview makes no network calls. Remove the comment from the last line to submit one job.

```python
from remotegpu import gpu

@gpu
def train(epochs=5):
    import torch
    x = torch.randn(256, 2, device="cuda")
    y = x.sum(dim=1, keepdim=True)
    model = torch.nn.Linear(2, 1).to("cuda")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = (model(x) - y).square().mean()
        loss.backward()
        optimizer.step()
    torch.save(model.state_dict(), "weights.pt")
    return {"loss": loss.item(), "gpu": torch.cuda.get_device_name(0)}

if __name__ == "__main__":
    print(train.preview(epochs=20))
    # print(train(epochs=20))
```

The local process uploads a generated Python script, waits for the remote process, downloads the output files and returns the JSON value. Your local CUDA device list stays unchanged. Put the **whole training loop** inside one function. Calling it once per batch would schedule one new job per batch.

| Python call | What it does |
| --- | --- |
| `train.preview(5)` | Return generated source without submitting |
| `train.local(5)` | Test locally in a fresh process using installed packages and hardware |
| `train(5)` | Submit, wait and return the function result |
| `job = train.submit(5)` | Submit and return a reconnectable job handle |
| `job.status()` | Check the run |
| `job.logs()` or `job.follow()` | Read saved text or iterate over live log chunks |
| `job.result(timeout=7200)` | Wait up to two hours for the job and retrieve its outputs |
| `job.download("experiment-1")` | Copy artifacts to a new directory |
| `Job(job.ref)` | Reconnect using the versioned reference |

Use `from remotegpu import Job` to reconnect. Keep the printed reference if you plan to switch computers. A timeout stops polling and leaves a remote job running. Synchronous calls default to one hour. For long training runs, use `.submit()`.

### Existing projects

Use one module-level function in a regular .py file. Import inside the function. Pass small JSON arguments and return finite JSON values with string keys. Save tensors to files and use `.item()` for scalars. Live tensors, closures, stacked decorators and notebook-defined functions are unsupported. The sample above explicitly uses CUDA. Choose a hardware-aware function such as the example in examples/mlp.py when testing on CPU.

```python
@gpu(files=["model.py"], datasets=["owner/dataset-slug"])
def experiment(learning_rate):
    from model import train_model
    return train_model(learning_rate)
```

Paths are relative to the entry file. The entire contents of each listed module travel with the job. Use `auto_imports=True` for static local imports, including packages. Review the preview before uploading. Dynamic imports can require explicit files. Use an existing dataset for large inputs. RemoteGPU caps each generated script at 500,000 bytes.

## Run a script from the terminal

These examples use the source distribution. Install PyTorch in the local environment for local ML examples. The first command previews the exact program, and the second starts one private job.

```console
remotegpu submit examples/train.py --auto-imports --preview -- --epochs 3
remotegpu submit examples/train.py --auto-imports --gpu t4x2 -- --epochs 3
```

Replace JOB_ID with the ID printed by submit. The arguments after `--` are passed to the training script.

```console
remotegpu list
remotegpu status JOB_ID
remotegpu logs JOB_ID --follow
remotegpu download JOB_ID -o experiment-1
remotegpu resume JOB_ID examples/train.py --auto-imports --wait -- --epochs 8
```

The final command submits another job. The example restores the first checkpoint and continues to a total of eight epochs. A script must explicitly load the checkpoint to resume. See the checkpoint section below.

## Python client

```python
from remotegpu import Client, Job

client = Client(provider="local")
job = client.submit("examples/train.py", auto_imports=True, args={"epochs": 3})
print(job.ref)
print(job.result())
print(job.directory)
print(client.history(limit=5))
next_job = job.resume("examples/train.py", auto_imports=True, args={"epochs": 8})
print(next_job.result())
```

Use `Client("kaggle")` to send the script remotely. The same API accepts a list of exact arguments such as `args=["--lr", "0.001"]`. A dictionary key becomes `--key`. True emits a flag, while False and None omit it.

## Execution settings

| Option | Behaviour |
| --- | --- |
| `--provider local` | Launch a separate process using the current interpreter |
| `--provider kaggle` | Submit a private script to your own account, the default for submit |
| `--gpu auto` | Use the local hardware or request Kaggle T4 ×2 |
| `--gpu cpu` | Disable visible CUDA devices and skip requesting a GPU |
| `--gpu t4x2`, `--gpu l4` | Request an accelerator from Kaggle, subject to access |
| `--file model.py` | Add an explicit helper module. Repeat for multiple files |
| `--auto-imports` | Follow imports found in local Python source |
| `--dataset owner/slug` | Attach an existing Kaggle dataset. Repeat for multiple inputs |
| `--internet --require "package==version"` | Opt into remote internet and install a named package. Repeat --require for more |
| `--wait --timeout 7200` | Wait for results with a polling time limit in seconds |
| `--json` | Print machine-readable output for automation |

The Python equivalents include `files`, `datasets`, `gpu`, `internet`, `auto_imports` and `requirements`. Your code controls placement of models and tensors. A T4 ×2 request still requires explicit multi-GPU code to use both devices. Remote internet is off by default. Local execution inherits the machine's normal permissions, network and environment.

## Outputs, history and checkpoints

Each run has its own output folder under `remotegpu-runs`. Set `REMOTEGPU_HOME` to an absolute path before starting a job to share history across projects. A SQLite database under .state records references, names, provider, state, timestamps, parent job, accelerator and a source fingerprint. It omits raw arguments and credentials. A local worker stages its script under .state while the process runs. The job directory can contain sensitive model files and logs.

- `remotegpu list` reads history for both providers. Use `--refresh` to update remote states.
- `remotegpu list --provider local --limit 2 --json` and `client.history(provider="local", limit=2)` return the latest two local jobs even when newer Kaggle jobs exist. Use `kaggle` for remote jobs. Only selected jobs are refreshed, so a local filter never contacts Kaggle.
- A script runs with its output folder as its working directory. Read source-relative assets through `__file__` and attached Kaggle data under `/kaggle/input`. Use absolute paths to local data in local mode.
- Save files in the working directory. Scripts can write a JSON object to the path in `os.environ["REMOTEGPU_RESULT"]`. Without that file the result defaults to an empty dictionary. The runtime sets `REMOTEGPU_OUTPUT` and `REMOTEGPU_PROVIDER` as well.
- For resume, write a checkpoint such as `checkpoint.pt` at the output root. The next script reads `os.environ.get("REMOTEGPU_CHECKPOINT")`. For a different filename pass `--checkpoint`. A new run needs its datasets, helper files, GPU selection and other settings specified again.
- Local resume can reuse a valid checkpoint left by a failed job. Remote resume needs accessible saved outputs from a completed Kaggle run. It attaches the previous kernel as an input, then verifies the selected checkpoint bytes against the downloaded version. A reset or failed remote session may lose unsaved training progress.
- A cached remote result can be reused without another download. Export with `-o` to a new folder. A network error during submission is never automatically resubmitted. Check the indicated Kaggle handle first.

## Private datasets

Use only data you are permitted to upload. Review a dedicated training-data folder before sending it.

```console
remotegpu dataset preview ./data
remotegpu dataset upload ./data --name training-data --license LICENSE_ID --confirm
remotegpu dataset status OWNER/SLUG
```

Replace LICENSE_ID with the applicable [Kaggle license identifier](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets_metadata.md). Wait for the dataset to be ready before using the printed slug with `--dataset`. Data files are staged as a ZIP with relative paths. The upload is private. Repeating an identical upload from the same history reuses the recorded first version when Kaggle still reports it. Changed content gets a new slug. No data is deleted automatically.

Common tabular, image, audio and tensor formats are accepted. Hidden files, source scripts and common credential names are excluded. Set Git-style patterns in .remotegpuignore at the data or script root. Preview files manually because automated filters can miss secrets. Treat a private upload as data sent to a third party.

## Examples and contributions

- **examples/hello.py** demonstrates offline function calls.
- **examples/mlp.py** trains a small network using a separate helper module.
- **examples/train.py** demonstrates CLI arguments, output files, validation and resume.
- **examples/fashion_mnist.py** previews a model using [Zalando Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist). Use `--kaggle` to submit or `--local-data PATH` with the extracted CSV files and local PyTorch and pandas.

See CONTRIBUTING.md for the test workflow, SECURITY.md for trust boundaries, PUBLISHING.md for PyPI setup and docs/VALIDATION.md for measured results. The official client is documented in [Kaggle CLI](https://github.com/Kaggle/kaggle-cli) and [kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md).
