"""A fake kosa8 Cloud: sandboxes whose `run_code` runs cells in a local namespace, shaped like the real API's answer."""

from __future__ import annotations

import ast
import base64
import contextlib
import io
import traceback
from typing import Any

import kosa8


class FakeSandbox:
    def __init__(self, cloud: FakeCloud, sandbox_id: str, kwargs: dict[str, Any]):
        self.cloud = cloud
        self.id = sandbox_id
        self.kwargs = kwargs
        self.ns: dict[str, Any] = {"__name__": "__main__"}
        self.cells: list[str] = []
        self.execs: list[tuple[str, float | None]] = []
        self.exec_result: dict[str, Any] = {"exit_code": 0, "stdout": "", "stderr": ""}
        self.timeouts: list[float | None] = []
        self.deleted = False

    def run_code(self, code: str, *, timeout_s: float | None = None) -> dict[str, Any]:
        self.cells.append(code)
        self.timeouts.append(timeout_s)
        out, err = io.StringIO(), io.StringIO()
        answer: dict[str, Any] = {"context": "default", "results": [], "stdout": "", "stderr": ""}
        try:
            tree = ast.parse(code, "<cell>", "exec")
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                exec(compile(tree, "<cell>", "exec"), self.ns)
                value = eval(compile(ast.Expression(last.value), "<cell>", "eval"), self.ns) if last else None
            if value is not None:
                answer["results"] = self._render(value)
        except BaseException as e:  # noqa: B036 - FinalAnswerException is a BaseException, like in the real kernel
            answer["error"] = {"name": type(e).__name__, "value": str(e), "traceback": traceback.format_exc()}
        answer["stdout"], answer["stderr"] = out.getvalue(), err.getvalue()
        return answer

    @staticmethod
    def _render(value: Any) -> list[dict[str, Any]]:
        items = []
        if hasattr(value, "save") and hasattr(value, "mode"):  # a PIL image
            buf = io.BytesIO()
            value.save(buf, format="PNG")
            items.append({"type": "image/png", "data": base64.b64encode(buf.getvalue()).decode()})
        items.append({"type": "text", "data": repr(value)})
        return items

    def exec(self, cmd: str, *, timeout_s: float | None = None) -> dict[str, Any]:
        self.execs.append((cmd, timeout_s))
        return dict(self.exec_result)

    def delete(self) -> None:
        if self.deleted:
            raise kosa8.Kosa8NotFoundError("gone")
        self.deleted = True


class FakeSandboxes:
    def __init__(self, cloud: FakeCloud):
        self.cloud = cloud

    def create(self, **kwargs: Any) -> FakeSandbox:
        box = FakeSandbox(self.cloud, f"sbx_fake{len(self.cloud.boxes)}", kwargs)
        self.cloud.boxes.append(box)
        return box

    def get(self, sandbox_id: str) -> FakeSandbox:
        for box in self.cloud.boxes:
            if box.id == sandbox_id:
                return box
        raise kosa8.Kosa8NotFoundError("not found")


class FakeCloud:
    def __init__(self) -> None:
        self.boxes: list[FakeSandbox] = []
        self.sandboxes = FakeSandboxes(self)
