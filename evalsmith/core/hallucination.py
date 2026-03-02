"""
Lightweight heuristic hallucination detection.

Strategy:
- Extract "entities" as capitalized words (not at sentence start) from ground truth.
- If the model output contains capitalized words absent from the ground truth
  AND absent from the user input, flag it as a potential hallucination.
"""

import re
from typing import FrozenSet


def extract_entities(text: str) -> FrozenSet[str]:
    """
    Extract likely named entities from text as capitalized tokens that are NOT
    the first word of a sentence.

    Heuristic: tokenize, drop the first token of every sentence boundary,
    keep tokens that start with an uppercase letter and contain at least one
    lowercase letter (avoids ALL-CAPS noise like acronyms in some contexts).
    """
    # Split into sentences on . ! ? and newlines
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text.strip())

    entities: set[str] = set()
    for sentence in sentences:
        words = sentence.split()
        # Skip the first word of each sentence (it's capitalized by convention)
        for word in words[1:]:
            # Strip punctuation from edges
            token = re.sub(r"^[^a-zA-Z]+|[^a-zA-Z]+$", "", word)
            if token and token[0].isupper() and any(c.islower() for c in token):
                entities.add(token)

    return frozenset(entities)


def is_hallucinated(
    output: str,
    ground_truth: str,
    user_input: str = "",
) -> bool:
    """
    Return True if the model output contains named entities not present in
    either the ground truth or the user input.

    Args:
        output:       The model-generated text to evaluate.
        ground_truth: The expected correct answer from the dataset.
        user_input:   The original row input (used to avoid false positives).
    """
    output_entities = extract_entities(output)
    known_entities = extract_entities(ground_truth) | extract_entities(user_input)
    new_entities = output_entities - known_entities
    return len(new_entities) > 0


def new_entities_in_output(
    output: str,
    ground_truth: str,
    user_input: str = "",
) -> FrozenSet[str]:
    """Return the set of new (potentially hallucinated) entities found in output."""
    output_entities = extract_entities(output)
    known_entities = extract_entities(ground_truth) | extract_entities(user_input)
    return output_entities - known_entities
