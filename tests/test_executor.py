"""Unit tests against a fake kosa8 Cloud (no network)."""

from __future__ import annotations

import PIL.Image
import pytest
from smolagents import CodeAgent, tool
from smolagents.utils import AgentError

from smolagents_kosa8 import Kosa8Executor
from smolagents_kosa8._executor import _packages

from .fake_kosa8 import FakeCloud
from .scripted_model import ScriptedModel


def test_creates_persistent_python_sandbox_with_ttl_and_labels(cloud: FakeCloud) -> None:
    ex = Kosa8Executor(cloud=cloud, labels={"team": "ml"}, size="1x2")
    (box,) = cloud.boxes
    assert box.kwargs["template"] == "python"
    assert box.kwargs["persistent"] is True
    assert box.kwargs["ttl_s"] == 3600
    assert box.kwargs["size"] == "1x2"
    assert box.kwargs["labels"] == {"integration": "smolagents", "team": "ml"}
    assert ex.sandbox_id == box.id
    ex.cleanup()


def test_create_kwargs_pass_through_and_ttl_none(cloud: FakeCloud) -> None:
    Kosa8Executor(cloud=cloud, ttl_s=None, create_kwargs={"env": {"A": "1"}, "region": "eu"}).cleanup()
    kw = cloud.boxes[0].kwargs
    assert "ttl_s" not in kw
    assert kw["env"] == {"A": "1"} and kw["region"] == "eu"


def test_state_persists_between_steps(cloud: FakeCloud) -> None:
    ex = Kosa8Executor(cloud=cloud)
    assert ex("x = 20\nprint('set')").logs == "set\n"
    out = ex("x + 22")
    assert out.output == "42"
    assert out.is_final_answer is False


def test_error_raises_agent_error_with_traceback(cloud: FakeCloud) -> None:
    ex = Kosa8Executor(cloud=cloud)
    with pytest.raises(AgentError, match="ZeroDivisionError"):
        ex("print('before')\n1/0")


def test_stderr_goes_to_logs(cloud: FakeCloud) -> None:
    ex = Kosa8Executor(cloud=cloud)
    out = ex("import sys\nsys.stderr.write('warn\\n')\nNone")
    assert "warn" in out.logs


def test_final_answer_via_tools(cloud: FakeCloud) -> None:
    from smolagents.default_tools import FinalAnswerTool

    ex = Kosa8Executor(cloud=cloud)
    ex.send_tools({"final_answer": FinalAnswerTool()})
    out = ex("final_answer({'n': 7, 't': (1, 2)})")
    assert out.is_final_answer is True
    assert out.output == {"n": 7, "t": (1, 2)}


def test_final_answer_not_overwritten_by_output(cloud: FakeCloud) -> None:
    from smolagents.default_tools import FinalAnswerTool

    ex = Kosa8Executor(cloud=cloud)
    ex.send_tools({"final_answer": FinalAnswerTool()})
    out = ex("print('x')\nfinal_answer('done')")
    assert out.output == "done" and out.is_final_answer


def test_send_variables(cloud: FakeCloud) -> None:
    ex = Kosa8Executor(cloud=cloud)
    ex.send_variables({"rows": [1, 2, 3], "name": "a"})
    assert ex("sum(rows), name").output == "(6, 'a')"


def test_pickle_refused_by_default(cloud: FakeCloud) -> None:
    import base64
    import pickle

    from smolagents.serialization import SerializationError

    ex = Kosa8Executor(cloud=cloud)
    payload = "pickle:" + base64.b64encode(pickle.dumps(1)).decode()
    cell = f"class FinalAnswerException(BaseException): pass\nraise FinalAnswerException({payload!r})"
    with pytest.raises(SerializationError):
        ex(cell)


def test_image_result_becomes_pil_image(cloud: FakeCloud) -> None:
    ex = Kosa8Executor(cloud=cloud)
    cloud.boxes[0].ns["img"] = PIL.Image.new("RGB", (4, 3), "red")
    out = ex("img")
    assert isinstance(out.output, PIL.Image.Image)
    assert out.output.size == (4, 3)


def test_timeout_is_passed(cloud: FakeCloud) -> None:
    ex = Kosa8Executor(cloud=cloud, timeout_s=30)
    ex("1")
    assert cloud.boxes[0].timeouts[-1] == 30


def test_packages_mapping() -> None:
    assert _packages(["numpy", "numpy.linalg", "PIL", "math", "os.path", "*", "sklearn.*", "smolagents"]) == [
        "numpy",
        "pillow",
        "scikit-learn",
    ]


def test_install_packages_runs_pip_once(cloud: FakeCloud) -> None:
    ex = Kosa8Executor(["pandas", "json"], cloud=cloud)
    box = cloud.boxes[0]
    ((cmd, timeout),) = box.execs
    assert cmd.startswith("python3 -m pip install") and cmd.endswith(" pandas")
    assert timeout == 600
    assert ex.installed_packages == ["pandas"]


def test_install_failure_raises_and_deletes_sandbox(cloud: FakeCloud) -> None:
    cloud.sandboxes.create = _failing_create(cloud)  # type: ignore[method-assign]
    with pytest.raises(AgentError, match="exit 1"):
        Kosa8Executor(["nosuchpkg"], cloud=cloud)
    assert cloud.boxes[0].deleted


def _failing_create(cloud: FakeCloud):  # type: ignore[no-untyped-def]
    create = type(cloud.sandboxes).create

    def wrapped(**kwargs):  # type: ignore[no-untyped-def]
        box = create(cloud.sandboxes, **kwargs)
        box.exec_result = {"exit_code": 1, "stdout": "", "stderr": "No matching distribution"}
        return box

    return wrapped


def test_cleanup_deletes_once_and_context_manager(cloud: FakeCloud) -> None:
    with Kosa8Executor(cloud=cloud) as ex:
        box = cloud.boxes[0]
    assert box.deleted
    ex.cleanup()  # second call is a no-op
    ex.delete()


def test_existing_sandbox_is_not_deleted(cloud: FakeCloud) -> None:
    box = cloud.sandboxes.create(template="python", persistent=True)
    ex = Kosa8Executor(cloud=cloud, sandbox=box.id)
    assert ex.sandbox is box
    ex.cleanup()
    assert not box.deleted
    assert len(cloud.boxes) == 1


@tool
def lookup_price(item: str) -> float:
    """Price of an item.

    Args:
        item: The item name.
    """
    return {"apple": 1.25, "pear": 2.0}[item]


def test_code_agent_multi_step_with_tool(cloud: FakeCloud) -> None:
    model = ScriptedModel(
        [
            "total = lookup_price('apple') * 4\nprint(total)",
            "total += lookup_price('pear')\nprint(total)",
            "final_answer(f'total={total}')",
        ]
    )
    with Kosa8Executor(cloud=cloud) as ex:
        agent = CodeAgent(tools=[lookup_price], model=model, executor=ex, max_steps=5)
        assert agent.run("What do 4 apples and a pear cost?") == "total=7.0"
    assert model.calls == 3
    assert cloud.boxes[0].deleted


def test_code_agent_runs_twice(cloud: FakeCloud) -> None:
    """smolagents sends tools at every run; final_answer must still work on the second (smolagents#2873)."""
    with Kosa8Executor(cloud=cloud) as ex:
        agent = CodeAgent(tools=[], model=ScriptedModel(["x = 5\nfinal_answer(x)"]), executor=ex, max_steps=3)
        assert agent.run("first") == 5
        agent.model = ScriptedModel(["final_answer(x + 1)"])
        assert agent.run("second", reset=False) == 6
        agent.model = ScriptedModel(["final_answer('again')"])
        assert agent.run("third") == "again"
