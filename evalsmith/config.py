"""
EvalSmith configuration.

API keys are read exclusively from environment variables.
Cost table maps "provider:model" → (input_cost_per_1k_tokens, output_cost_per_1k_tokens).
Prices are in USD and approximate as of early 2025.
"""

import logging
import os
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


def get_api_key(env_var: str) -> str:
    """Return the value of an environment variable or raise a clear error."""
    value = os.environ.get(env_var)
    if not value:
        raise EnvironmentError(
            f"Missing required environment variable: {env_var}\n"
            f"Set it with: export {env_var}=<your-key>"
        )
    return value


# Cost table: provider:model → ($/1k input tokens, $/1k output tokens)
COST_TABLE: Dict[str, Tuple[float, float]] = {
    # OpenAI
    "openai:gpt-4o": (0.005, 0.015),
    "openai:gpt-4o-mini": (0.00015, 0.0006),
    "openai:gpt-4-turbo": (0.01, 0.03),
    "openai:gpt-3.5-turbo": (0.0005, 0.0015),
    # Anthropic
    "anthropic:claude-3-opus": (0.015, 0.075),
    "anthropic:claude-3-sonnet": (0.003, 0.015),
    "anthropic:claude-3-haiku": (0.00025, 0.00125),
    "anthropic:claude-3-5-sonnet": (0.003, 0.015),
    # Google Gemini
    "google:gemini-1.5-pro": (0.0035, 0.0105),
    "google:gemini-1.5-flash": (0.000075, 0.0003),
    "google:gemini-pro": (0.0005, 0.0015),
}


def get_cost_rates(model_key: str) -> Tuple[float, float]:
    """
    Return (input_cost_per_1k, output_cost_per_1k) for a given model key.

    Falls back to a zero-cost entry with a warning if the model is unknown.
    """
    if model_key in COST_TABLE:
        return COST_TABLE[model_key]

    logger.warning(
        "Unknown model key '%s' — cost tracking disabled for this model.", model_key
    )
    return (0.0, 0.0)
