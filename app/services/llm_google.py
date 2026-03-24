# app/services/llm_google.py
from __future__ import annotations

import logging
import google.generativeai as genai

from app.config import settings

logger = logging.getLogger(__name__)

genai.configure(api_key=settings.google_api_key)


class GoogleLLM:
    """Google Generative AI wrapper tuned for structured RAG answers."""

    def __init__(self) -> None:
        self.model_name = settings.google_chat_model
        self.generation_config = genai.types.GenerationConfig(
            temperature=0.2,
            top_p=0.9,
            max_output_tokens=768,
            stop_sequences=["</final>"],
        )

    def _make_candidates(self, model_name: str) -> list[str]:
        candidates = [model_name]
        if not model_name.startswith("models/"):
            candidates.append(f"models/{model_name}")
        return candidates

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        model_name = settings.google_chat_model
        candidates = self._make_candidates(model_name)

        last_err: Exception | None = None

        for name in candidates:
            # 1) Try with system_instruction (best, but not supported by some models like gemma)
            try:
                model = genai.GenerativeModel(
                    name,
                    generation_config=self.generation_config,
                    system_instruction=system_prompt,
                )
                resp = model.generate_content(user_prompt)
                text = getattr(resp, "text", None)
                if not text:
                    raise RuntimeError(f"Empty response text. Raw response: {resp}")
                return text.strip()

            except Exception as e:
                msg = str(e)
                last_err = e

                # If the model doesn't support developer instruction, retry using combined prompt
                if "Developer instruction is not enabled" in msg or "developer instruction" in msg.lower():
                    logger.warning("Model %s does not support system_instruction. Falling back to combined prompt.", name)
                else:
                    logger.exception("Google LLM failed using system_instruction model=%s: %s", name, msg)
                    # For other errors, still attempt fallback once

                # 2) Fallback: combine prompts into one user message (works for gemma models)
                try:
                    model = genai.GenerativeModel(name, generation_config=self.generation_config)
                    prompt = f"SYSTEM:\n{system_prompt}\n\nUSER:\n{user_prompt}\n"
                    resp = model.generate_content(prompt)
                    text = getattr(resp, "text", None)
                    if not text:
                        raise RuntimeError(f"Empty response text. Raw response: {resp}")
                    return text.strip()

                except Exception as e2:
                    last_err = e2
                    logger.exception("Google LLM failed using combined prompt model=%s: %s", name, str(e2))

        if last_err:
            raise RuntimeError(f"All models failed. Last error: {str(last_err)}") from last_err
        raise RuntimeError("LLM generation failed with unknown error")


google_llm = GoogleLLM()