"""`Kosa8Executor`: smolagents' remote Python executor on a kosa8 Cloud microVM sandbox."""

from __future__ import annotations

import base64
import binascii
import shlex
import sys
from collections.abc import Iterable, Mapping
from io import BytesIO
from typing import Any

import kosa8
import PIL.Image
from smolagents.local_python_executor import CodeOutput
from smolagents.monitoring import AgentLogger, LogLevel
from smolagents.remote_executors import RemotePythonExecutor
from smolagents.utils import AgentError

__all__ = ["Kosa8Executor"]

#: Import names whose pip distribution has another name.
_DISTRIBUTIONS = {
    "PIL": "pillow",
    "cv2": "opencv-python-headless",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
    "bs4": "beautifulsoup4",
    "dateutil": "python-dateutil",
}

_TEXT_TYPES = ("text", "json", "html", "markdown", "latex", "image/svg+xml")


def _packages(imports: Iterable[str]) -> list[str]:
    """pip distributions for authorized imports: top-level names, no wildcards or standard library modules."""
    out: list[str] = []
    for name in imports:
        top = name.strip().split(".", 1)[0]
        if not top or top == "*" or top in sys.stdlib_module_names or top == "smolagents":
            continue
        pkg = _DISTRIBUTIONS.get(top, top)
        if pkg not in out:
            out.append(pkg)
    return out


class Kosa8Executor(RemotePythonExecutor):
    """Run a `CodeAgent`'s Python actions in a kosa8 Cloud sandbox (a sealed microVM).

    The sandbox runs one long-lived Python process, so variables, imports and functions persist
    from one step to the next, as with the E2B, Modal and Blaxel executors. Pass it to an agent
    with `CodeAgent(..., executor=Kosa8Executor())`, and call `cleanup()` (or use it as a context
    manager) to delete the sandbox when you are done.

    Args:
        additional_imports (`list[str]`, *optional*): Packages to pip install in the sandbox at start.
            Standard library modules and wildcards are skipped, and import names such as `PIL` map to their
            distribution (`pillow`).
        logger (`AgentLogger`, *optional*): Logger for output and errors. Defaults to an INFO-level `AgentLogger`.
        allow_pickle (`bool`, default `False`): Allow pickle for values that cannot be sent as safe JSON.
            Pickle deserialization can execute arbitrary code: leave it off unless you need it.
        cloud (`kosa8.Cloud`, *optional*): A ready kosa8 Cloud client. Otherwise one is made from `api_key`.
        api_key (`str`, *optional*): kosa8 Cloud API key. Defaults to `KOSA8_API_KEY`, then the key `kosa8 login` saved.
        base_url (`str`, *optional*): kosa8 Cloud API address. Defaults to `https://api.kosa8.com`.
        sandbox (`kosa8.CloudSandbox` or `str`, *optional*): An existing persistent sandbox (or its id) to use
            instead of creating one. The executor does not delete a sandbox it did not create.
        template (`str`, default `"python"`): kosa8 template for a new sandbox.
        size (`str`, *optional*): vCPU x GiB for a new sandbox, such as `"1x2"` or `"4x8"`.
        ttl_s (`int`, default `3600`): Lifetime of a new sandbox in seconds (60 s to 90 days). kosa8 deletes it
            when this runs out, so a crashed process cannot leave it running. `None` sets no lifetime.
        labels (`dict[str, str]`, *optional*): Labels for a new sandbox.
        create_kwargs (`dict`, *optional*): Other arguments for `kosa8.Cloud().sandboxes.create`, such as
            `env`, `region`, `egress` or `secrets`.
        timeout_s (`float`, *optional*): Time limit for one code step. Defaults to kosa8's limit.
        install_timeout_s (`float`, default `600`): Time limit for one `pip install`.
    """

    def __init__(
        self,
        additional_imports: list[str] | None = None,
        logger: AgentLogger | None = None,
        allow_pickle: bool = False,
        *,
        cloud: kosa8.Cloud | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        sandbox: Any = None,
        template: str = "python",
        size: str | None = None,
        ttl_s: int | None = 3600,
        labels: Mapping[str, str] | None = None,
        create_kwargs: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
        install_timeout_s: float = 600,
    ):
        super().__init__(list(additional_imports or []), logger or AgentLogger(level=LogLevel.INFO), allow_pickle)
        self.timeout_s = timeout_s
        self.install_timeout_s = install_timeout_s
        self._owned = False
        self.cloud = cloud if cloud is not None else kosa8.Cloud(api_key=api_key, base_url=base_url)
        if sandbox is not None:
            self.sandbox = self.cloud.sandboxes.get(sandbox) if isinstance(sandbox, str) else sandbox
        else:
            kwargs: dict[str, Any] = {"template": template, "persistent": True, **dict(create_kwargs or {})}
            if size is not None:
                kwargs["size"] = size
            if ttl_s is not None:
                kwargs.setdefault("ttl_s", ttl_s)
            kwargs["labels"] = {"integration": "smolagents", **dict(labels or {}), **dict(kwargs.get("labels") or {})}
            self.logger.log("Starting kosa8 sandbox...", level=LogLevel.INFO)
            self.sandbox = self.cloud.sandboxes.create(**kwargs)
            self._owned = True
        try:
            self.installed_packages = self.install_packages(self.additional_imports)
        except BaseException:
            self.cleanup()
            raise
        self.logger.log(f"kosa8 sandbox {self.sandbox.id} is running", level=LogLevel.INFO)

    @property
    def sandbox_id(self) -> str:
        return str(self.sandbox.id)

    def run_code_raise_errors(self, code: str) -> CodeOutput:
        """Run Python code in the sandbox's Python process and return its output.

        Returns:
            `CodeOutput`: the value of the last expression (a `PIL.Image` for an image), the printed output,
            and whether `final_answer` was called.

        Raises:
            `AgentError`: when the code raised.
        """
        r = self.sandbox.run_code(code, timeout_s=self.timeout_s) or {}
        logs = r.get("stdout") or ""
        if r.get("stderr"):
            logs += r["stderr"]
        err = r.get("error")
        if err:
            name, value = err.get("name", ""), err.get("value", "")
            if name == self.FINAL_ANSWER_EXCEPTION:
                return CodeOutput(output=self._decode_final_answer(value), logs=logs, is_final_answer=True)
            raise AgentError(
                f"{logs}\nExecuting code yielded an error:\n{name}\n{value}\n{err.get('traceback', '')}", self.logger
            )
        return CodeOutput(output=_main_result(r.get("results") or []), logs=logs, is_final_answer=False)

    def install_packages(self, additional_imports: list[str]) -> list[str]:
        """pip install packages in the sandbox's Python (a shell command, so it is not held to the code step limit)."""
        packages = _packages(additional_imports)
        if not packages:
            return []
        self.logger.log(f"Installing {', '.join(packages)} in the kosa8 sandbox...", level=LogLevel.INFO)
        cmd = "python3 -m pip install --quiet --disable-pip-version-check --root-user-action=ignore " + " ".join(
            shlex.quote(p) for p in packages
        )
        r = self.sandbox.exec(cmd, timeout_s=self.install_timeout_s)
        exit_code, stdout, stderr = _exec_fields(r)
        if exit_code != 0:
            raise AgentError(
                f"Installing {', '.join(packages)} failed (exit {exit_code}):\n{stdout}{stderr}", self.logger
            )
        # The Python process may have imported importlib metadata caches before the install.
        self.sandbox.run_code("import importlib\nimportlib.invalidate_caches()")
        return packages

    def _patch_final_answer_with_exception(self, final_answer_tool: Any) -> None:
        # Patch once: smolagents sends tools at every run, and patching an already patched tool
        # breaks final_answer from the second run on (huggingface/smolagents#2873).
        if "_forward" in vars(type(final_answer_tool)):
            return
        super()._patch_final_answer_with_exception(final_answer_tool)

    def cleanup(self) -> None:
        """Delete the sandbox, if this executor created it. Safe to call more than once."""
        if not self._owned or getattr(self, "sandbox", None) is None:
            return
        sandbox, self.sandbox = self.sandbox, None
        self._owned = False
        try:
            self.logger.log(f"Deleting kosa8 sandbox {sandbox.id}...", level=LogLevel.INFO)
            sandbox.delete()
        except kosa8.Kosa8NotFoundError:
            pass
        except Exception as e:
            self.logger.log_error(f"Error deleting kosa8 sandbox {sandbox.id}: {e}")

    def delete(self) -> None:
        """Same as `cleanup()`."""
        self.cleanup()

    def __enter__(self) -> Kosa8Executor:
        return self

    def __exit__(self, *exc: object) -> None:
        self.cleanup()

    def _decode_final_answer(self, value: str) -> Any:
        decode = getattr(self, "deserialize_final_answer", None)  # public in newer smolagents
        if decode is not None:
            return decode(value, self.allow_pickle)
        return self._deserialize_final_answer(value, self.allow_pickle)


def _exec_fields(r: Any) -> tuple[int, str, str]:
    if isinstance(r, Mapping):
        return int(r.get("exit_code", r.get("exit", 0)) or 0), r.get("stdout") or "", r.get("stderr") or ""
    return int(getattr(r, "exit_code", 0) or 0), getattr(r, "stdout", "") or "", getattr(r, "stderr", "") or ""


def _main_result(results: list[Mapping[str, Any]]) -> Any:
    """The last expression's value: its image when it has one, else its text."""
    if not results:
        return None
    for item in reversed(results):
        if item.get("type") == "image/png" and item.get("data"):
            try:
                return PIL.Image.open(BytesIO(base64.b64decode(item["data"])))
            except (binascii.Error, OSError, ValueError):
                break
    for item in reversed(results):
        if item.get("type") in _TEXT_TYPES and item.get("data") is not None:
            return item["data"]
    return None
