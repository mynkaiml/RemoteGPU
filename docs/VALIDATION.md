# Validation record for 0.2.0b1

## Automated checks

The Linux test suite passed 62 tests on CPython 3.12.16 and 3.13.5. It covers function extraction, JSON arguments, imports, file selection, SQLite history, reconnecting across processes, timeouts, failed runs, streams, private dataset staging, cache behaviour, argument validation, artifact export and checkpoint mismatches.

The installed Kaggle client was version 2.2.6. Tests build real SDK requests and replace the network transport. One test executes the generated CPU script from the request in a fresh Python process, retrieves the returned JSON value of 42, and checks the accompanying binary output. No credentials are required.

## Local PyTorch checks

| Experiment | Observed result |
| --- | --- |
| Checkpoint run | Trained the two-input network for three epochs, then restored the model and optimizer and continued to epoch eight |
| Reproducibility | All tensors matched the separate uninterrupted eight-epoch run exactly on this CPU |
| Synthetic validation | 63 correct predictions on 64 held-out generated points |
| Fashion-MNIST | 85.39% accuracy on 10,000 test images after two training epochs |
| Fashion-MNIST loss | Mean training loss fell from 0.6803 to 0.4537 |

The Fashion-MNIST test used both CSV files from [Zalando's Kaggle dataset](https://www.kaggle.com/datasets/zalando-research/fashionmnist), PyTorch 2.16.0+cpu, seed 42, batch size 256 and Adam at 0.001. The source package contains the training program. The data and model weights remain outside the distribution. Results can change across platforms.

## Interactive branch

The [interactive test run](https://github.com/mynkaiml/RemoteGPU/actions/runs/51799633752) passed all eight matrix jobs on Linux and Windows with Python 3.11–3.14. The Python 3.12 Linux job passed 78 tests and a separate integration check on a disposable Jupyter server. The check used a token, a non-root URL prefix and an existing IPython kernel. It verified a separate process, shared state across calls, file execution, error handling and reconnection.

To repeat the integration check from a checkout in a fresh Python environment, run these commands.

```console
python -m pip install -e ".[interactive]" "jupyter-server>=2.14,<3" "ipykernel>=6"
python tests/jupyter_smoke.py
```

The next check is [a live GPU session](interactive.md) with Kaggle's own proxy. Record the OS, Python version, reported GPU and whether model state survived a new call. Omit URLs and credentials.

## Live acceptance checks still needed

The hosted Kaggle service was not used to run code. Before a stable release, test login, an actual private GPU execution, log streaming, output retrieval, attachment of a prior kernel for resume and a private upload of a permissible sample. See [GitHub Actions](https://github.com/mynkaiml/RemoteGPU/actions/workflows/ci.yml) for current Windows and Linux test results. The PyPI deployment workflow also needs a real publisher configuration.
