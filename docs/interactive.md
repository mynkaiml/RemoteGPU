# Use one Kaggle GPU session from your laptop

**Experimental.** A notebook session can keep model weights, tensors and optimizer state in memory between commands. This feature uses Kaggle's Jupyter Server connection. A hosted Kaggle GPU check is still pending. Use a new notebook so a test cannot overwrite variables in an existing experiment.

## 1. Start the server

1. Open a private [Kaggle notebook](https://www.kaggle.com/code/new). Select a GPU under **Settings → Accelerator** and start the session. This uses your Kaggle quota.
2. Run this cell in Kaggle. Wait for it to finish.

```python
import torch

assert torch.cuda.is_available(), "Select a GPU in Kaggle and restart the session"
print(torch.cuda.get_device_name(0))
rg_marker = "created in the Kaggle tab"
```

3. In Kaggle, choose **Run → Kaggle Jupyter Server**. Under **Manually Connect**, copy the **VS Code Compatible URL** for this running session. Keep it private. Anyone with access to this address may be able to execute code in your session.
4. Choose one connection method below. You can use the notebook editor or a regular Python script. Avoid running two cells at once against the same kernel.

## 2A. Run notebook cells directly from VS Code

Install the Microsoft Python and Jupyter extensions. Open a local `.ipynb`, then **Select Kernel → Select Another Kernel → Existing Jupyter Server**. Enter the URL in VS Code's server prompt and choose the running Python kernel. Run two cells separately.

```python
import torch

print(torch.cuda.get_device_name(0))
rg_model = torch.nn.Linear(2, 1).to("cuda")
```

```python
print(rg_model(torch.ones(1, 2, device="cuda")))
```

The second cell should print a tensor on CUDA. If you want to share variables with the Kaggle tab, verify that `print(rg_marker)` works too. A server can host multiple kernels. A new kernel gets its own namespace. VS Code's ordinary **Run Python File** command still uses the selected Python interpreter.

## 2B. Use RemoteGPU from a local Python script

Run these commands in a local terminal with Python 3.11+ and Git. Once cloned, the interactive extra installs the Jupyter client. Local PyTorch is optional.

```console
git clone --branch interactive https://github.com/mynkaiml/RemoteGPU.git
cd RemoteGPU
python -m pip install -e ".[interactive]"
python examples/live_gpu.py
```

Paste the URL **only** into the hidden terminal prompt. If your terminal cannot hide input, use VS Code's integrated terminal. The SDK connects to an existing Python kernel, checks for CUDA, and makes a test tensor. The [demo](../examples/live_gpu.py) creates a model in one cell, trains in a second cell and reads metrics back in a third. Expect a CUDA device, a weight near 3 and a bias near 2. Then run `print(rg_model.weight.device)` in the same Kaggle kernel to check that the model survived disconnection.

For an existing project, put the following in a file that runs **locally**.

```python
import remotegpu

with remotegpu.connect("kaggle") as session:
    print(session.gpu_names)
    print(session.evaluate("rg_marker"))
    session.run("import torch")
    session.run('model = torch.nn.Linear(2, 1).to("cuda")')
    session.run('print(model(torch.ones(1, 2, device="cuda")))')
    print(session.evaluate("model.weight.tolist()"))
```

To run a reviewed local script, use `session.run_file("train.py")`. RemoteGPU sends that one file as a notebook cell. Imports, paths and GPU operations resolve on Kaggle. Move any required data or helper modules to the remote environment first. Avoid code that depends on a script's `__file__` or CLI arguments. Keep secrets out of source. The source limit is 500 KB.

## 2C. Use a live terminal

Run `python -m remotegpu connect kaggle` and paste the private URL at the hidden prompt. At `gpu>`, enter one line at a time.

```text
import torch
x = torch.tensor([2., 3.], device="cuda")
print(x.square())
:quit
```

Use `:run train.py` for a multiline cell. Python assignments stay on the kernel. A remote exception can leave earlier changes in place.

## 3. Save your work and stop

The SDK disconnects when you leave the context. It leaves the notebook and GPU allocation running. Save and download important outputs in Kaggle, then stop the session there to end GPU use. Restarting the kernel or losing the session clears in-memory variables.

## Troubleshooting

- **No matching kernel** — Run a Python cell in Kaggle first. Keep the session running.
- **Multiple kernels** — Identify the intended Python kernel in Jupyter and pass its ID with `kernel_id=` or `--kernel-id`. The SDK won't guess.
- **HTTP error or expired URL** — Copy a fresh VS Code Compatible URL from the running session. The Kaggle CLI token and the Jupyter URL serve different purposes.
- **No CUDA** — Check the accelerator in Kaggle. By default the SDK requires PyTorch and a working CUDA tensor. Pass `require_gpu=False` only for an intentional CPU session.
- **Timeout or disconnect** — Inspect the original kernel before repeating any command. Remote code may still be running. Use `timeout=7200` to wait longer than the default one hour.
- **Credentials** — Keep the URL out of notebooks, Git history, screenshots, chat and debug logs. End the session if the URL leaks.

For a job with automatic artifact downloads, use [batch mode](usage.md). Interactive mode streams text and returns small JSON values with `evaluate()`. Its files live on the server.

[Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks) · [VS Code Jupyter servers](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management)
