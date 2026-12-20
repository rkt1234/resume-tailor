"""FakeChatModel: a scripted stand-in for Gemini so graph tests are free and deterministic.

- `structured[SchemaName]` is a queue of objects returned by `.with_structured_output(Schema)`.
  The last item is reused once the queue is down to one, so loops can repeat it.
- `tool_turns` is a queue of AIMessages (usually with tool_calls) returned by plain/bound calls;
  when it is empty the model answers with a plain "done" message (no more tool calls).
"""

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, Field


class FakeChatModel(BaseChatModel):
    model_config = {"arbitrary_types_allowed": True}

    structured: dict[str, list[Any]] = Field(default_factory=dict)
    tool_turns: list[AIMessage] = Field(default_factory=list)
    endless_tool_call: AIMessage | None = None  # if set, the model never stops calling tools
    calls: list[str] = Field(default_factory=list)  # log of what was asked, for assertions
    seen_messages: list[list[BaseMessage]] = Field(default_factory=list)
    gate: asyncio.Event | None = None  # if set, structured calls wait for it (to pause a run)

    def last_prompt(self, schema: str) -> str:
        """The last human message sent to `.with_structured_output(<schema>)`."""
        for name, msgs in zip(reversed(self.calls), reversed(self.seen_messages), strict=True):
            if name == schema:
                return str(msgs[-1].content)
        raise AssertionError(f"no {schema} call recorded")

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append("chat")
        self.seen_messages.append(list(messages))
        if self.endless_tool_call is not None:
            msg = self.endless_tool_call
        elif self.tool_turns:
            msg = self.tool_turns.pop(0)
        else:
            msg = AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "FakeChatModel":  # type: ignore[override]
        return self

    def with_structured_output(  # type: ignore[override]
        self, schema: type[BaseModel], **kwargs: Any
    ) -> Runnable[Any, Any]:
        name = schema.__name__

        def respond(messages: Any) -> Any:
            self.calls.append(name)
            self.seen_messages.append(list(messages))
            queue = self.structured.get(name)
            if not queue:
                raise AssertionError(f"FakeChatModel has no scripted {name}")
            return queue.pop(0) if len(queue) > 1 else queue[0]

        async def arespond(messages: Any) -> Any:
            if self.gate is not None:
                await self.gate.wait()
            return respond(messages)

        return RunnableLambda(respond, afunc=arespond)


def tool_call(name: str, args: dict[str, Any], call_id: str = "c1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def fake_chat(model: FakeChatModel) -> Callable[[str], FakeChatModel]:
    return lambda role: model
