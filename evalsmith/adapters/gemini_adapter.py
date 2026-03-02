"""
Google Gemini adapter. Reads GOOGLE_API_KEY from environment.
"""

import time
import logging

from evalsmith.adapters.base import BaseModelAdapter, ModelResponse
from evalsmith.config import get_api_key

logger = logging.getLogger(__name__)


class GeminiAdapter(BaseModelAdapter):
    """Adapter for Google Gemini models (e.g. gemini-1.5-pro, gemini-1.5-flash)."""

    def __init__(self, model: str) -> None:
        super().__init__(model)
        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise ImportError(
                "google-generativeai package is required for the Gemini adapter. "
                "Install it with: pip install google-generativeai"
            ) from exc

        api_key = get_api_key("GOOGLE_API_KEY")
        genai.configure(api_key=api_key)
        self._genai = genai
        self._gemini_model = genai.GenerativeModel(model)

    def run(self, prompt_template: str, user_input: str) -> ModelResponse:
        full_prompt = self.build_prompt(prompt_template, user_input)

        logger.debug("Gemini [%s] › %s", self.model, full_prompt[:80])

        start = time.perf_counter()
        response = self._gemini_model.generate_content(full_prompt)
        latency_ms = (time.perf_counter() - start) * 1000

        text = response.text if hasattr(response, "text") else ""

        # Gemini returns token counts in usage_metadata when available.
        usage = getattr(response, "usage_metadata", None)
        input_tokens = getattr(usage, "prompt_token_count", 0) or 0
        output_tokens = getattr(usage, "candidates_token_count", 0) or 0

        return ModelResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
        )
