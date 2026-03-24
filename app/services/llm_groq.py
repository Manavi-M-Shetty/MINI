# app/services/llm_groq.py
from __future__ import annotations

import logging
from typing import Optional

from groq import Groq
from app.config import settings

logger = logging.getLogger(__name__)


class GroqLLM:
    def __init__(self) -> None:
        self.client: Optional[Groq] = None

    def _get_client(self) -> Groq:
        # Lazy init so the app can start even if key is missing
        if self.client is not None:
            return self.client

        api_key = getattr(settings, "groq_api_key", None)
        if not api_key:
            raise RuntimeError("groq_api_key is not set in settings (.env)")

        self.client = Groq(api_key=api_key)
        return self.client

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        client = self._get_client()

        model = getattr(settings, "groq_model", "llama3-70b-8192")
        temperature = float(getattr(settings, "groq_temperature", 0.2))
        max_tokens = int(getattr(settings, "groq_max_tokens", 800))

        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        text = (resp.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError(f"Empty Groq response: {resp}")
        return text


groq_llm = GroqLLM()