# First public release

The proposed distribution is `remotegpu` version `0.2.0b1`, with a Python import named `remotegpu`. Confirm availability on PyPI before the first release. A name check or pending publisher does not reserve the name.

## 1. Verify the release candidate

Use a fresh checkout and virtual environment. Move any previously built dist directory outside the project before building. Run the commands in CONTRIBUTING.md, followed by these.

```bash
python -m build
python -m twine check --strict dist/*
```

Confirm that GitHub Actions passed on the intended commit. After reviewing the preview from the README, run one end-to-end GPU job under your own Kaggle account. Verify the reported CUDA device, downloaded metrics and loadable model weights. Update the beta status in the README with the real result. Keep test outputs outside the release.

## 2. Set up PyPI Trusted Publishing

Sign in at [PyPI](https://pypi.org/) with your own account. Create a GitHub environment named `pypi` in your repository settings and restrict deployment to reviewed release tags. Configure approval protection where available.

Open [PyPI publishing settings](https://pypi.org/manage/account/publishing/) and create a pending GitHub publisher for the first release.

| Field | Value |
| --- | --- |
| PyPI project | `remotegpu` |
| Owner | `mynkaiml` |
| Repository | `RemoteGPU` |
| Workflow | `release.yml` |
| Environment | `pypi` |

Use your actual values if you renamed anything. If PyPI rejects the name, change the distribution name in pyproject.toml, the installation instructions and the pending publisher before releasing. Keep credentials out of the repository.

## 3. Release the beta

Publishing a GitHub Release triggers the included workflow. An ordinary push or pull request runs checks only. Review the commit, create a GitHub prerelease with tag `v0.2.0b1`, and publish that release when you intend to distribute the code publicly. The workflow checks the version, runs the tests, builds both archives, validates them, then requests an identity token in the deployment job. Approve the deployment if required.

Verify the PyPI project page belongs to your account and test in a clean environment after publishing.

```bash
python -m pip install "remotegpu==0.2.0b1"
python -c "from remotegpu import gpu, Job; print('Import OK')"
```

For later releases increment the project version, use the matching Git tag and review the release artifacts. PyPI file names cannot be reused.

[PyPI pending publishers](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) · [Python Packaging User Guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/)
