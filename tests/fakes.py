"""Fake chat models so every LLM code path can be tested without an API key."""

from __future__ import annotations

import json
from typing import Any, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda


class FakeChat(BaseChatModel):
    """Answers with ``respond(messages) -> str | AIMessage``.

    * ``bind_tools`` returns the same model (tool calls come from ``respond``)
    * ``with_structured_output`` returns ``structured(messages)`` if given,
      else parses ``respond``'s JSON into the schema.
    """

    respond: Callable[[list[BaseMessage]], Any]
    structured: Callable[[list[BaseMessage], type], Any] | None = None
    calls: list = []

    @property
    def _llm_type(self) -> str:
        return "fake-chat"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(messages)
        out = self.respond(messages)
        msg = out if isinstance(out, AIMessage) else AIMessage(content=str(out))
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        def run(prompt_value):
            msgs = prompt_value.to_messages() if hasattr(prompt_value, "to_messages") else prompt_value
            if isinstance(msgs, str):
                from langchain_core.messages import HumanMessage
                msgs = [HumanMessage(content=msgs)]
            if self.structured is not None:
                return self.structured(msgs, schema)
            return schema.model_validate(json.loads(self.respond(msgs)))
        return RunnableLambda(run)


def last_human(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if m.type == "human":
            return m.content
    return ""
