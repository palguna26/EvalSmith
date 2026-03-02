"""
Cost calculation from token usage.
"""

from evalsmith.config import get_cost_rates


def calculate_cost(model_key: str, input_tokens: int, output_tokens: int) -> float:
    """
    Calculate the USD cost for a single inference call.

    Args:
        model_key:     "provider:model", e.g. "openai:gpt-4o"
        input_tokens:  Number of prompt tokens consumed.
        output_tokens: Number of completion tokens generated.

    Returns:
        Estimated cost in USD.
    """
    input_rate, output_rate = get_cost_rates(model_key)
    return (input_tokens / 1000.0) * input_rate + (output_tokens / 1000.0) * output_rate


def cost_per_correct(total_cost: float, correct_count: int) -> float:
    """
    Return cost per correct answer.

    Args:
        total_cost:    Total USD spent across all inferences.
        correct_count: Number of responses that matched ground truth.

    Returns:
        USD per correct answer, or 0.0 if no correct answers.
    """
    if correct_count == 0:
        return 0.0
    return total_cost / correct_count
