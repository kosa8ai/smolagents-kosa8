# Changelog

## 0.1.0

- First version: `Kosa8Executor`, a smolagents `RemotePythonExecutor` that runs a `CodeAgent`'s Python actions in a kosa8 Cloud microVM sandbox (smolagents 1.26).
- One long-lived Python process per sandbox, so state persists across steps; `final_answer`, tools and variables follow smolagents' remote protocol (safe JSON, pickle only with `allow_pickle=True`).
- Packages install with `pip` through a shell command, so installs are not held to the code step limit; import names map to distributions (`PIL` to `pillow`) and standard library modules are skipped.
- An image as the last expression comes back as a `PIL.Image`.
- New sandboxes get a `ttl_s` (default 1 hour) and are deleted by `cleanup()`; an existing sandbox passed in is never deleted.
- Registered under the `smolagents.executors` entry point as `kosa8`, for the executor registry smolagents plans.
