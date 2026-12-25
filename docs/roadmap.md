# How you can help

Choose one task, then check [the open issues](https://github.com/mynkaiml/RemoteGPU/issues) for someone already working on it. Comment on a matching issue or [propose a new one](https://github.com/mynkaiml/RemoteGPU/issues/new/choose). The [contributor guide](../CONTRIBUTING.md) walks through your first pull request.

## Starter tasks

| If you enjoy… | Try this | How to know it works |
| --- | --- | --- |
| [Writing tutorials · #1](https://github.com/mynkaiml/RemoteGPU/issues/1) | Add a “Find your first model” walkthrough to [QUICKSTART.md](../QUICKSTART.md) | A new user can run the demo, find its ID, read its logs and export model.json to a new directory, offline. |
| [Python tests · #2](https://github.com/mynkaiml/RemoteGPU/issues/2) | Extend [test_provider.py](../tests/test_provider.py) with quota edge cases | A simulated over-limit account shows zero hours remaining. Missing accelerators are omitted. A refresh timestamp survives conversion. |
| [CLI development · #3](https://github.com/mynkaiml/RemoteGPU/issues/3) | Extend [doctor](../src/remotegpu/cli.py) to show the optional PyTorch version | Test both installed and missing packages. Use package metadata so the command never imports PyTorch or contacts Kaggle. |

## Next feature

[Filter run history by provider · #4](https://github.com/mynkaiml/RemoteGPU/issues/4). Apply the filter before the limit in the [history store](../src/remotegpu/_storage.py). Follow it through the [client](../src/remotegpu/client.py) and [CLI](../src/remotegpu/cli.py). A local-only query with refresh enabled should never contact Kaggle. Include tests with mixed providers.

## Before a stable release

- Verify private job submission on an authorized Kaggle account. Confirm the requested accelerator and check that a downloaded checkpoint can be loaded.
- Verify reconnect, logs, remote resume and dataset upload with synthetic inputs. Record the tested versions and sanitized outcomes in [the validation record](VALIDATION.md).
- Review platform coverage and resolve reproducible issues before adding another provider. Keep the [provider interface](../src/remotegpu/providers.py) small enough to test offline.

No contributor needs to spend Kaggle quota. If you voluntarily try a live job, keep account details private and share only a minimal, sanitized report.
