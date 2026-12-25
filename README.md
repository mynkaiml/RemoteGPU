![RemoteGPU · Launch Kaggle jobs from your editor](https://raw.githubusercontent.com/mynkaiml/RemoteGPU/main/docs/remote-gpu.svg)

# RemoteGPU

Write a training loop in a Python file. Test it locally, preview exactly what will be sent to Kaggle, then submit a private job and download the weights.

[![Tests on Linux and Windows](https://github.com/mynkaiml/RemoteGPU/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mynkaiml/RemoteGPU/actions/workflows/ci.yml)

**Python 3.11+** · **0.2.0b1** · [MIT](https://github.com/mynkaiml/RemoteGPU/blob/main/LICENSE) · [Quickstart](https://github.com/mynkaiml/RemoteGPU/blob/main/QUICKSTART.md) · [API and CLI](https://github.com/mynkaiml/RemoteGPU/blob/main/docs/usage.md) · [Good first issues](https://github.com/mynkaiml/RemoteGPU/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)

> **Beta status** · Local training, checkpoint recovery and request generation with the official Kaggle client have been tested. Live GPU jobs and private dataset uploads still need verification. [See the test results](https://github.com/mynkaiml/RemoteGPU/blob/main/docs/VALIDATION.md).

## Want a live notebook session?

[Interactive mode](docs/interactive.md) is experimental. Open a GPU notebook on Kaggle and connect once from a local Python script. Each call uses the same Python kernel. The model stays in GPU memory until the kernel ends or you release it.

```python
import remotegpu

with remotegpu.connect("kaggle") as session:
    session.run("import torch")
    session.run('model = torch.nn.Linear(2, 1).to("cuda")')
    print(session.evaluate("str(model.weight.device)"))
```

Install the optional `.[interactive]` extra from this checkout. Enter the private Jupyter URL at the hidden prompt. [Try the training demo](examples/live_gpu.py). Live Kaggle verification is pending.

## Try it on your laptop

In a Python virtual environment, run these commands. The demo works offline after installation, with no account, GPU or PyTorch required.

```bash
git clone --branch interactive https://github.com/mynkaiml/RemoteGPU.git
cd RemoteGPU
python -m pip install .
remotegpu demo
```

You should see `Learned y = 3.0x + 2.0 on cpu` and the location of your saved `model.json`. Try `remotegpu list` to see the run in your history.

## One function, two places to run it

Save this as `train.py`. This example previews the job and uploads nothing. To train locally, install PyTorch and uncomment the local call.

```python
from remotegpu import gpu


@gpu
def train(steps=100):
    import torch

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.linspace(-1, 1, 128, device=device).reshape(-1, 1)
    model = torch.nn.Linear(1, 1).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = (model(x) - (3 * x + 2)).square().mean()
        loss.backward()
        optimizer.step()
    torch.save(model.state_dict(), "weights.pt")
    return {"loss": loss.item(), "device": device}


if __name__ == "__main__":
    print(train.preview())
    # print(train.local())  # Run on this machine
    # print(train())        # Submit to Kaggle and wait for the result
```

Kaggle runs the entire function in a separate session. Your editor stays local. Keep imports inside the function, pass JSON values, and write large outputs to files. Each remote call starts a new job, so put the whole training loop inside it.

### Ready to try Kaggle?

```console
remotegpu demo --kaggle --preview
remotegpu auth kaggle
remotegpu quota
```

Review the preview for sensitive data. When you're ready to spend GPU quota, run `remotegpu demo --kaggle`. Access and accelerator availability depend on your Kaggle account. Remote internet access defaults to off.

### Already have a script?

Preview the bundled [training script](https://github.com/mynkaiml/RemoteGPU/blob/main/examples/train.py) and its local imports. Remove `--preview` to submit.

```console
remotegpu submit examples/train.py --auto-imports --preview -- --epochs 3
```

| What you want to do | Where to start |
| --- | --- |
| Call a function without a GPU | [Offline example](https://github.com/mynkaiml/RemoteGPU/blob/main/examples/hello.py) |
| Train a classifier with a local helper module | [PyTorch MLP](https://github.com/mynkaiml/RemoteGPU/blob/main/examples/mlp.py) |
| Attach an existing dataset | [Fashion-MNIST](https://github.com/mynkaiml/RemoteGPU/blob/main/examples/fashion_mnist.py) |
| Reconnect, follow logs or resume from a checkpoint | [Job guide](https://github.com/mynkaiml/RemoteGPU/blob/main/docs/usage.md#outputs-history-and-checkpoints) |

## Build it with us

New to open source? [Pick a starter task](https://github.com/mynkaiml/RemoteGPU/blob/main/docs/roadmap.md), comment on the issue, and open a draft pull request when you have something to show. You can work on docs, CLI behavior and tests entirely offline.

If you're trying the demo for the first time, tell us **which step made you stop and look something up**. [Ask for help with a first contribution](https://github.com/mynkaiml/RemoteGPU/issues/new?template=question.yml) or [suggest a change](https://github.com/mynkaiml/RemoteGPU/issues/new/choose). The maintainer is [@mynkaiml](https://github.com/mynkaiml).

[Contributor guide](https://github.com/mynkaiml/RemoteGPU/blob/main/CONTRIBUTING.md) · [Code of conduct](https://github.com/mynkaiml/RemoteGPU/blob/main/CODE_OF_CONDUCT.md) · [Security and data handling](https://github.com/mynkaiml/RemoteGPU/blob/main/SECURITY.md)

RemoteGPU is an independent open-source project. Kaggle and its hardware providers have no affiliation with this project.
