"""A model that answers with fixed code steps, so agent tests need no LLM."""

from __future__ import annotations

from typing import Any

from smolagents.models import ChatMessage, MessageRole, Model


class ScriptedModel(Model):
    def __init__(self, steps: list[str]):
        super().__init__(model_id="scripted")
        self.steps = list(steps)
        self.calls = 0

    def generate(self, messages: list[Any], stop_sequences: list[str] | None = None, **kwargs: Any) -> ChatMessage:
        step = self.steps[min(self.calls, len(self.steps) - 1)]
        self.calls += 1
        return ChatMessage(role=MessageRole.ASSISTANT, content=f"Thought: next step.\n<code>\n{step}\n</code>")
