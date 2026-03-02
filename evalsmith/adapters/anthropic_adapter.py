"""
Anthropic adapter. Reads ANTHROPIC_API_KEY from environment.
"""

import time
import logging

from evalsmith.adapters.base import BaseModelAdapter, ModelResponse
from evalsmith.config import get_api_key

logger = logging.getLogger(__name__)


class AnthropicAdapter(BaseModelAdapter):
    """Adapter for Anthropic Claude models (e.g. claude-3-opus, claude-3-haiku)."""

    # Anthropic requires a max_tokens value; use a safe default.
    DEFAULT_MAX_TOKENS = 2048

    def __init__(self, model: str, max_tokens: int = DEFAULT_MAX_TOKENS) -> None:
        super().__init__(model)
        try:
            import anthropic as _anthropic
        except ImportError as exc:
            raise ImportError(
                "anthropic package is required for the Anthropic adapter. "
                "Install it with: pip install anthropic"
            ) from exc

        api_key = get_api_key("ANTHROPIC_API_KEY")
        self._client = _anthropic.Anthropic(api_key=api_key)
        self.max_tokens = max_tokens

    def run(self, prompt_template: str, user_input: str) -> ModelResponse:
        full_prompt = self.build_prompt(prompt_template, user_input)

        logger.debug("Anthropic [%s] › %s", self.model, full_prompt[:80])

        start = time.perf_counter()
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": full_prompt}],
        )
        latency_ms = (time.perf_counter() - start) * 1000

        text = "".join(
            block.text for block in response.content if hasattr(block, "text")
        )

        return ModelResponse(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_ms=latency_ms,
        )
