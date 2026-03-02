"""
Lightweight heuristic hallucination detection.

Strategy:
- Extract "entities" as capitalized words from ground truth (inclusive: all
  capitalized tokens, so short noun phrases like "George Orwell" are fully
  captured).
- Extract entities from model output strictly (skip sentence-first words to
  suppress convention capitalisation).
- If the output contains capitalized tokens absent from the ground truth AND
  the user input -> flag as a potential hallucination.
"""

import re
from typing import FrozenSet


def _extract_strict(text: str) -> FrozenSet[str]:
    """
    Extract capitalized tokens that are NOT the first word of a sentence.

    Used for model *output* to avoid flagging words that are capitalised purely
    by sentence convention.
    """
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    entities: set[str] = set()
    for sentence in sentences:
        words = sentence.split()
        for word in words[1:]:  # skip sentence-first word
            token = re.sub(r"^[^a-zA-Z]+|[^a-zA-Z]+$", "", word)
            if token and token[0].isupper() and any(c.islower() for c in token):
                entities.add(token)
    return frozenset(entities)


def _extract_inclusive(text: str) -> FrozenSet[str]:
    """
    Extract ALL capitalized tokens from text, including sentence-first words.

    Used for ground truth and user input so that short noun phrases like
    "George Orwell" contribute every token to the known-entity set.
    """
    entities: set[str] = set()
    for word in text.split():
        token = re.sub(r"^[^a-zA-Z]+|[^a-zA-Z]+$", "", word)
        if token and token[0].isupper() and any(c.islower() for c in token):
            entities.add(token)
    return frozenset(entities)


def extract_entities(text: str) -> FrozenSet[str]:
    """Return capitalized entity tokens from text (inclusive mode). Public API."""
    return _extract_inclusive(text)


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
    output_entities = _extract_strict(output)
    known_entities = _extract_inclusive(ground_truth) | _extract_inclusive(user_input)
    return bool(output_entities - known_entities)


def new_entities_in_output(
    output: str,
    ground_truth: str,
    user_input: str = "",
) -> FrozenSet[str]:
    """Return the set of new (potentially hallucinated) entities found in output."""
    output_entities = _extract_strict(output)
    known_entities = _extract_inclusive(ground_truth) | _extract_inclusive(user_input)
    return output_entities - known_entities
