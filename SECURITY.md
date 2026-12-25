# Security and data handling

Run only trusted scripts, imports, model files and packages. Each job can execute arbitrary Python in its runtime. A local process inherits your OS privileges and environment. Process separation provides a clean working directory, without sandbox isolation.

RemoteGPU requests private Kaggle scripts with internet disabled by default. Each submission transmits function or script source, selected helper modules, argument values, package requests, and input references to Kaggle. All these can be retained by the provider. Keep credentials out of code, arguments and logs. Review preview output and the dataset file list before submitting. The pattern filter only detects some common secret formats. A data archive can contain private information even when all its filenames are safe.

Use the official Kaggle login flow on your machine. Never send tokens through a chat, issue, repository, screenshot or shared file. Keep the project history, generated scripts, logs and model weights in a private user-owned folder. Use a new output directory for each export. A checkpoint comparison confirms the bytes match the selected file. Only restore artifacts from a trusted origin.

If a secret is accidentally included, revoke it with its issuer and check the saved job, logs and repository history. Report security issues through the repository's private reporting channel when available, or contact the maintainer privately. Do not include active credentials or private samples.

## Interactive sessions

Treat a Jupyter connection URL like a password, including any secret embedded in the URL path. Use only a URL copied from your own running Kaggle session. Use the hidden terminal prompt and keep network debug logging off. Never share the URL in an issue, screenshot, notebook or source file. Stop the session in Kaggle if it leaks.

A session executes each submitted cell immediately in the selected kernel. Earlier variables and credentials available to that kernel may be accessible to the code. Review every line before using `run_file`. Only run trusted code and connect to a trusted server. Disconnecting the client leaves the kernel running.
