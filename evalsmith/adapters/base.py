"""
Base adapter interface for all LLM providers.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class ModelResponse:
    """Normalized response returned by every adapter."""

    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class BaseModelAdapter(ABC):
    """Abstract base class for all LLM provider adapters."""

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    def run(self, prompt_template: str, user_input: str) -> ModelResponse:
        """
        Execute a single inference call.

        Args:
            prompt_template: The system/prompt template string.  {input} will
                             be substituted with user_input before sending.
            user_input: The row-level input from the dataset.

        Returns:
            ModelResponse with text, token counts, and latency.
        """
        ...

    def build_prompt(self, prompt_template: str, user_input: str) -> str:
        """
        Substitute {input} placeholder in the prompt template with user_input.
        If no placeholder is found, append the user_input as a new line.
        """
        if "{input}" in prompt_template:
            return prompt_template.replace("{input}", user_input)
        return f"{prompt_template}\n\n{user_input}"

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model!r})"
