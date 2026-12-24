"""llama-cpp-python inference: base GGUF with optional LoRA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ChatResult:
    text: str
    mode: str
    note: str


def _format_prompt(user_prompt: str) -> str:
    return f"### Instruction:\n{user_prompt.strip()}\n\n### Response:\n"


def chat_llama_cpp(
    base_gguf: Path,
    user_prompt: str,
    lora_gguf: Path | None = None,
    max_tokens: int = 128,
) -> ChatResult:
    try:
        from llama_cpp import (  # ty: ignore[import-not-found]  # optional [inference] extra
            Llama,
        )
    except ImportError as exc:
        return ChatResult(
            text="",
            mode="unavailable",
            note=f"llama-cpp-python not installed: {exc}",
        )

    if not base_gguf.is_file():
        return ChatResult(
            text="",
            mode="missing_model",
            note=f"Base GGUF not found: {base_gguf}",
        )

    kwargs: dict[str, object] = {
        "model_path": str(base_gguf),
        "n_ctx": 2048,
        "verbose": False,
    }
    if lora_gguf and lora_gguf.is_file():
        kwargs["lora_path"] = str(lora_gguf)

    llm = Llama(**kwargs)
    prompt = _format_prompt(user_prompt)
    out = llm.create_completion(prompt=prompt, max_tokens=max_tokens, temperature=0.1)
    text = str(out["choices"][0]["text"]).strip()
    mode = "base_plus_lora" if lora_gguf and lora_gguf.is_file() else "base_only"
    return ChatResult(text=text, mode=mode, note="measured inference")
