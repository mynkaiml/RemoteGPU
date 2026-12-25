# Your first RemoteGPU contribution

You can contribute without a GPU, Kaggle credentials or PyTorch. Start by running a real training job on your CPU. If the instructions leave you guessing, a small docs fix is welcome.

## Find a task or ask for help

- Browse [good first issues](https://github.com/mynkaiml/RemoteGPU/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or the [roadmap](docs/roadmap.md). Check the comments and linked pull requests to avoid duplicating someone else's work.
- Comment with what you want to try. For example, “I can work on this. I plan to add a failing test first. Is there an edge case to cover?”
- For a new idea, [open an issue](https://github.com/mynkaiml/RemoteGPU/issues/new/choose). Include a tiny example of how someone would use it. Discuss a provider, API change or new dependency with [@mynkaiml](https://github.com/mynkaiml) first. Small fixes can go straight to a pull request.
- Use [private reporting](SECURITY.md) for security concerns. Follow the [code of conduct](CODE_OF_CONDUCT.md).

## Get a working copy

[Fork RemoteGPU](https://github.com/mynkaiml/RemoteGPU/fork) on GitHub. Replace YOUR-USERNAME with your GitHub username. Use Git and Python 3.11 or later.

```console
git clone https://github.com/YOUR-USERNAME/RemoteGPU.git
cd RemoteGPU
git remote add upstream https://github.com/mynkaiml/RemoteGPU.git
git switch -c improve-demo
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in PowerShell. If activation is blocked, use `.\.venv\Scripts\python.exe` in place of `python` below.

```console
python -m pip install -e ".[dev]"
python -m remotegpu demo
python -m pytest -q tests/test_sdk.py
```

The demo should fit `y = 3.0x + 2.0` and write a model file. The SDK tests build real Kaggle requests with a simulated network. No login is needed.

## Send the change

Keep each pull request focused on one problem. Add a regression test for a fix, or a copyable example for a feature. Run the commands you document.

```console
python -m ruff check src tests examples
python -m ruff format --check src tests examples
python -m pytest -q
git status --short
git add -p
git diff --cached
```

Stage new files by name with `git add path/to/file`. Check for credentials, personal paths, generated job code, logs, data and model files before committing.

```console
git commit -m "Describe the change in one line"
git push -u origin improve-demo
```

Open a pull request from your branch into `mynkaiml/RemoteGPU` on `main`. Use **Closes #123** with the actual issue number if your patch resolves it. Include the commands you ran and the result. If you're stuck, open a draft and ask a specific question. Follow-up commits pushed to the same branch update the pull request.

Pull-request checks must stay offline after installation. Keep paid or quota-consuming tests manual. Contributions are distributed under the project's [MIT license](LICENSE).

## Code map

| Module | Responsibility |
| --- | --- |
| _function.py and client.py | Decorators and submission of scripts |
| config.py | Run configuration, payloads and checkpoint descriptors |
| _files.py and _payload.py | Source selection, validation and code generation |
| _runtime.py | Code embedded in generated scripts. Keep its imports self-contained |
| providers.py | Submission, status, log and download operations |
| _local.py and _worker.py | Asynchronous execution and status files |
| _kaggle.py | Official client integration, metadata and versioned jobs |
| _storage.py and jobs.py | SQLite history, artifact staging, waiting and resume |
| datasets.py | Private dataset archive and reuse |
| cli.py | Command parsing and output |
