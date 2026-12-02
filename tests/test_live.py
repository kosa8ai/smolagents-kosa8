"""Live tier: real kosa8 Cloud sandboxes, with a scripted model (no LLM). Skipped unless KOSA8_API_KEY is set.

Every sandbox gets a 10 minute lifetime (`ttl_s`) and a label, and is deleted at the end of its test.
"""

from __future__ import annotations

import kosa8
import PIL.Image
import pytest
from smolagents import CodeAgent, tool
from smolagents.utils import AgentError

from smolagents_kosa8 import Kosa8Executor

from .scripted_model import ScriptedModel

pytestmark = pytest.mark.kosa8_live

LABELS = {"purpose": "smolagents-kosa8-tests"}


def executor(**kw: object) -> Kosa8Executor:
    kw.setdefault("ttl_s", 600)
    kw.setdefault("labels", LABELS)
    return Kosa8Executor(**kw)  # type: ignore[arg-type]


@tool
def lookup_price(item: str) -> float:
    """Price of an item.

    Args:
        item: The item name.
    """
    return {"apple": 1.25, "pear": 2.0}[item]


def test_code_agent_multi_step_state_tool_and_final_answer() -> None:
    model = ScriptedModel(
        [
            "import math\ntotal = lookup_price('apple') * 4\nprint('after apples', total)",
            "total += lookup_price('pear')\nprint('after pear', total)",
            "final_answer({'total': total, 'sqrt': round(math.sqrt(total), 3)})",
        ]
    )
    with executor() as ex:
        sandbox_id = ex.sandbox_id
        agent = CodeAgent(tools=[lookup_price], model=model, executor=ex, max_steps=5)
        answer = agent.run("What do 4 apples and a pear cost?")
        assert answer == {"total": 7.0, "sqrt": 2.646}
        assert model.calls == 3
        logs = [s.observations for s in agent.memory.steps if getattr(s, "observations", None)]
        assert any("after apples 5.0" in o for o in logs) and any("after pear 7.0" in o for o in logs)
        # A second run on the same agent and sandbox keeps working.
        agent.model = ScriptedModel(["final_answer(total * 2)"])
        assert agent.run("Double it.", reset=False) == 14.0
    with pytest.raises(kosa8.Kosa8NotFoundError):
        kosa8.Cloud().sandboxes.get(sandbox_id).run_code("1")


def test_errors_images_variables_and_installs() -> None:
    with executor(additional_imports=["PIL"]) as ex:
        assert ex.installed_packages == ["pillow"]
        ex.send_variables({"rows": [1, 2, 3]})
        assert ex("sum(rows)").output == "6"
        with pytest.raises(AgentError, match="ZeroDivisionError"):
            ex("1/0")
        out = ex("from PIL import Image\nImage.new('RGB', (8, 5), 'blue')")
        assert isinstance(out.output, PIL.Image.Image), out.output
        assert out.output.size == (8, 5)
