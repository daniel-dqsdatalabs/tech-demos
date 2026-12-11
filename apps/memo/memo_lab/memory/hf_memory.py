"""Load merged Qwen Memory checkpoint and answer EM sub-queries."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from memo_lab.vendor_hooks import prepare_prompt_for_checking_mem_knowledge


class _CausalLanguageModel(Protocol):
    def generate(self, **kwargs: object) -> torch.LongTensor: ...


@dataclass
class MemoryReply:
    question: str
    answer: str
    raw: str


class HuggingFaceMemory:
    """Memory model (MEM) — parametric answers, no corpus retrieval."""

    def __init__(self, checkpoint_dir: Path, device: str | None = None) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model: AutoModelForCausalLM | None = None
        self._tokenizer: PreTrainedTokenizerBase | None = None

    def load(self) -> None:
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_dir, trust_remote_code=True)
        if not isinstance(tokenizer, PreTrainedTokenizerBase):
            raise TypeError("Tokenizer must be a PreTrainedTokenizerBase")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            self.checkpoint_dir,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        model = model.to(self.device)
        model.eval()
        self._tokenizer = tokenizer
        self._model = model

    def _answer_sync(self, question: str, max_new_tokens: int = 256) -> MemoryReply:
        model = self._model
        tokenizer = self._tokenizer
        if model is None or tokenizer is None:
            raise RuntimeError("Memory checkpoint not loaded")

        messages = [{"role": "user", "content": question}]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(self.device)
        generative = cast(_CausalLanguageModel, model)
        with torch.no_grad():
            output_ids = generative.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        decoded = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        generated = decoded if isinstance(decoded, str) else decoded[0]
        answer = _extract_answer_field(generated)
        return MemoryReply(question=question, answer=answer, raw=generated)

    async def answer(self, question: str, **_kwargs: object) -> MemoryReply:
        return self._answer_sync(question)


def _extract_answer_field(text: str) -> str:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    payload = fence.group(1) if fence else text
    try:
        data = json.loads(payload)
        if isinstance(data, dict) and "answer" in data:
            return str(data["answer"]).strip()
    except json.JSONDecodeError:
        pass
    return text


class MemoryOpenAIAdapter:
    """OpenAI-compatible facade so official Executive code can query MEM locally."""

    def __init__(self, memory: HuggingFaceMemory) -> None:
        self._memory = memory
        self.chat = _ChatNamespace(self)


class _ChatNamespace:
    def __init__(self, parent: MemoryOpenAIAdapter) -> None:
        self.completions = _Completions(parent)


class _Completions:
    def __init__(self, parent: MemoryOpenAIAdapter) -> None:
        self._parent = parent

    async def create(self, *, model: str, messages: list[dict], **_kwargs: object):
        content = messages[-1]["content"]
        relf = (
            content
            if "Answer this question" in content
            else prepare_prompt_for_checking_mem_knowledge(content)
        )
        reply = await self._parent._memory.answer(relf)

        class _Message:
            def __init__(self, text: str) -> None:
                self.content = text

        class _Choice:
            def __init__(self, text: str) -> None:
                self.message = _Message(text)

        class _Response:
            def __init__(self, text: str) -> None:
                self.choices = [_Choice(text)]

        return _Response(reply.answer)
