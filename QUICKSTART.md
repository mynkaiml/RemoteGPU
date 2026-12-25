# Run RemoteGPU in five minutes

Use Python 3.11 or newer. Clone the repository or extract the source archive, then open the folder containing pyproject.toml in VS Code. Choose Terminal → New Terminal.

## Windows PowerShell

These commands avoid changing the PowerShell script execution policy.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\remotegpu.exe doctor
.\.venv\Scripts\remotegpu.exe demo
```

## Ubuntu and macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
remotegpu doctor
remotegpu demo
```

The offline demo should print **Learned y = 3.0x + 2.0 on cpu** and the path to model.json. You can import the installed package from any Python file using this virtual environment. In VS Code choose **Python → Select Interpreter** and select .venv.

## Find your first model

After the offline demo, open another terminal in the **same project folder**
with the same virtual environment selected (or use the PowerShell executable
path above). List the saved jobs:

```console
remotegpu list
```

Find the completed `local-…` job printed by the demo. Replace `JOB_ID` in the
next two commands with that exact ID:

```console
remotegpu logs JOB_ID
remotegpu download JOB_ID -o my-first-model
```

The logs should include `Trained on cpu in 60 steps`. The download exports a
copy to `my-first-model/`, which must be a new directory. Open
`my-first-model/model.json`; it should contain `{"weight": 3.0, "bias": 2.0}`.
The folder also includes `remotegpu-result.json`. No GPU or Kaggle account is
needed for these steps.

## First GPU test

In PowerShell, replace `remotegpu` below with `.\.venv\Scripts\remotegpu.exe` if the environment is inactive. The first three commands inspect the code, open sign-in and check quota.

```console
remotegpu demo --kaggle --preview
remotegpu auth kaggle
remotegpu quota
```

The next command uploads a small private script and uses some GPU quota. Keep its run reference.

```console
remotegpu demo --kaggle
```

Look for a GPU name and a saved model. If you see an access error, check your account verification and quota. A queue delay is normal. If the terminal stops waiting, use `remotegpu list` followed by `remotegpu status JOB_ID` and `remotegpu download JOB_ID`. Starting the demo again creates a new job.

## Your first real network

For a remote two-epoch classifier run with the included Fashion-MNIST example, use the environment's Python interpreter. The first line previews the code. The second starts a separate GPU job.

```console
python examples/fashion_mnist.py
python examples/fashion_mnist.py --kaggle --epochs 2
```

The downloaded folder should contain fashion-mnist.pt and remotegpu-result.json. To use your own script, see the [SDK and CLI guide](docs/usage.md). Keep secrets out of script text, arguments and data folders.
