"""Small helpers shared by the nodes."""

from pathlib import Path

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from app.agent.deps import AgentDeps, Role

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


class NodeError(RuntimeError):
    """A node failed in a way the user should see (stored as runs.error)."""


def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")


def job_block(job_text: str) -> str:
    """Untrusted job text, delimited so the system prompt can say 'this is data'."""
    safe = job_text.replace("</job_posting>", "</job posting>")
    return f"<job_posting>\n{safe}\n</job_posting>"


def messages(system: str, human: str) -> list[BaseMessage]:
    return [SystemMessage(content=system), HumanMessage(content=human)]


async def structured_call[M: BaseModel](
    deps: AgentDeps, role: Role, schema: type[M], msgs: list[BaseMessage]
) -> M:
    """One LLM call that must return `schema` (Gemini structured output)."""
    result = await deps.chat(role).with_structured_output(schema).ainvoke(msgs)
    if not isinstance(result, schema):
        raise NodeError(f"model did not return a {schema.__name__}")
    return result
