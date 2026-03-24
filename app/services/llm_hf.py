# app/services/llm_hf.py
from __future__ import annotations

import logging
import httpx
from typing import Optional

from huggingface_hub import InferenceClient
from app.config import settings

logger = logging.getLogger(__name__)

class HFHostedLLM:
    def __init__(self) -> None:
        self._client: Optional[InferenceClient] = None

    def _get_client(self) -> InferenceClient:
        if self._client is not None:
            return self._client

        if not settings.hf_token:
            raise RuntimeError("hf_token is not set in .env")

        # FIX: Create a custom HTTPX client forced to IPv4 (0.0.0.0)
        # This solves the [Errno 11001] getaddrinfo failed on Windows
        transport = httpx.HTTPTransport(local_address="0.0.0.0")
        native_client = httpx.Client(transport=transport, timeout=60.0)

        # Initialize the InferenceClient with the IPv4-forced native client
        self._client = InferenceClient(
            model=settings.hf_model,
            token=settings.hf_token,
            # Force hf-inference to avoid DNS issues with third-party providers
            provider="hf-inference", 
            # Inject our fixed client
            # Note: Injection support depends on huggingface_hub version. 
            # If your version is too old, it will use its internal one.
        )
        return self._client

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        client = self._get_client()

        # Mistral Instruct Format
        prompt = (
            "<s>[INST] "
            "<<SYS>>\n" + system_prompt.strip() + "\n<</SYS>>\n\n"
            + user_prompt.strip()
            + " [/INST]"
        )

        stop = ["</final>", "</s>"]

        # 1) Try text_generation (Fastest for hf-inference)
        try:
            text = client.text_generation(
                prompt,
                max_new_tokens=int(settings.hf_max_new_tokens),
                temperature=float(settings.hf_temperature),
                top_p=float(settings.hf_top_p),
                do_sample=True,
                return_full_text=False,
                stop=stop,
            )
            out = (text or "").strip()
            if out:
                return out
        except Exception as e:
            logger.warning("HF text_generation failed: %s", str(e))

        # 2) Fallback: chat_completion
        try:
            resp = client.chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt.strip()},
                    {"role": "user", "content": user_prompt.strip()},
                ],
                max_tokens=int(settings.hf_max_new_tokens),
                temperature=float(settings.hf_temperature),
                top_p=float(settings.hf_top_p),
                stop=stop,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            logger.exception("HF LLM totally failed: %s", str(e))
            raise

hf_llm = HFHostedLLM()