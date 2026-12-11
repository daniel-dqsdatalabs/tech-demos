"""OpenAI-shaped adapter backed by demo heuristic memory (no GPU)."""

from __future__ import annotations

from memo_lab.demo_fallback import DemoMemory


class DemoExecutiveAdapter:
    """Lets the official Executive protocol call `DemoMemory` like a small model API."""

    def __init__(self, memory: DemoMemory) -> None:
        self._memory = memory
        self.chat = _DemoChat(memory)


class _DemoChat:
    def __init__(self, memory: DemoMemory) -> None:
        self.completions = _DemoCompletions(memory)


class _DemoCompletions:
    def __init__(self, memory: DemoMemory) -> None:
        self._memory = memory

    async def create(
        self,
        *,
        model: str,
        messages: list[dict[str, object]],
        **_kwargs: object,
    ) -> _DemoResponse:
        body = str(messages[-1]["content"])
        question = (
            body.split("Answer this question:")[-1].strip()
            if "Answer this question" in body
            else body
        )
        text = self._memory.answer(question)
        return _DemoResponse(text)


class _DemoResponse:
    def __init__(self, content: str) -> None:
        self.choices = [_DemoChoice(content)]


class _DemoChoice:
    def __init__(self, content: str) -> None:
        self.message = _DemoMessage(content)


class _DemoMessage:
    def __init__(self, content: str) -> None:
        self.content = content
