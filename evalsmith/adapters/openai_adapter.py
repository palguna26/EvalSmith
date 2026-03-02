"""
OpenAI adapter. Reads OPENAI_API_KEY from environment.
"""

import time
import logging
from typing import Optional

from evalsmith.adapters.base import BaseModelAdapter, ModelResponse
from evalsmith.config import get_api_key

logger = logging.getLogger(__name__)


class OpenAIAdapter(BaseModelAdapter):
    """Adapter for OpenAI chat completion models (e.g. gpt-4o, gpt-4o-mini)."""

    def __init__(self, model: str) -> None:
        super().__init__(model)
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "openai package is required for the OpenAI adapter. "
                "Install it with: pip install openai"
            ) from exc

        api_key = get_api_key("OPENAI_API_KEY")
        self._client = OpenAI(api_key=api_key)

    def run(self, prompt_template: str, user_input: str) -> ModelResponse:
        full_prompt = self.build_prompt(prompt_template, user_input)

        logger.debug("OpenAI [%s] › %s", self.model, full_prompt[:80])

        start = time.perf_counter()
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": full_prompt}],
        )
        latency_ms = (time.perf_counter() - start) * 1000

        choice = response.choices[0]
        usage = response.usage

        return ModelResponse(
            text=choice.message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            latency_ms=latency_ms,
        )
