"""Patch module for upstream synthesis scripts expecting OPENAI_CLIENT."""

from __future__ import annotations

import os

from openai import AsyncOpenAI, OpenAI

BASE_URL = os.environ.get(
    "MEMO_SYNTH_BASE_URL", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
)
API_KEY = os.environ.get("MEMO_SYNTH_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
MODEL_NAME = os.environ.get("MEMO_SYNTH_MODEL", os.environ.get("OPENAI_MODEL_NAME", "gpt-4o-mini"))

OPENAI_CLIENT = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)
SYNC_OPENAI_CLIENT = OpenAI(base_url=BASE_URL, api_key=API_KEY)
