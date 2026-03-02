"""
Dataset loader and model runner.
"""

import csv
import logging
from pathlib import Path
from typing import List, Tuple

from evalsmith.adapters.base import BaseModelAdapter
from evalsmith.core.cost import calculate_cost
from evalsmith.core.scoring import RunResult

logger = logging.getLogger(__name__)


def load_dataset(
    path: str,
    input_col: str,
    ground_truth_col: str,
) -> List[Tuple[str, str]]:
    """
    Load a CSV dataset and return a list of (input, ground_truth) tuples.

    Args:
        path:             Path to the CSV file.
        input_col:        Column name for user inputs.
        ground_truth_col: Column name for expected outputs.

    Returns:
        List of (input, ground_truth) tuples.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        KeyError:          If expected columns are missing.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    rows: List[Tuple[str, str]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        # Validate columns on first read
        headers = reader.fieldnames or []
        missing = {input_col, ground_truth_col} - set(headers)
        if missing:
            raise KeyError(
                f"CSV is missing required columns: {missing}. "
                f"Available: {list(headers)}"
            )
        for row in reader:
            rows.append((row[input_col].strip(), row[ground_truth_col].strip()))

    logger.info("Loaded %d rows from %s", len(rows), path)
    return rows


def run_model(
    adapter: BaseModelAdapter,
    model_key: str,
    prompt_template: str,
    dataset: List[Tuple[str, str]],
) -> List[RunResult]:
    """
    Run the adapter over every row in the dataset and collect results.

    Args:
        adapter:          Initialized model adapter.
        model_key:        "provider:model" string for cost tracking.
        prompt_template:  Prompt to send; {input} is substituted per row.
        dataset:          List of (user_input, ground_truth) tuples.

    Returns:
        List of RunResult, one per dataset row.
    """
    results: List[RunResult] = []

    for idx, (user_input, ground_truth) in enumerate(dataset):
        logger.info("[%d/%d] Running case #%d …", idx + 1, len(dataset), idx)
        try:
            response = adapter.run(prompt_template, user_input)
            cost = calculate_cost(model_key, response.input_tokens, response.output_tokens)
            result = RunResult(
                case_index=idx,
                user_input=user_input,
                ground_truth=ground_truth,
                output=response.text,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                latency_ms=response.latency_ms,
                cost_usd=cost,
            )
        except Exception as exc:
            logger.error("Case #%d failed: %s", idx, exc)
            # Insert a failed RunResult so row indices remain consistent
            result = RunResult(
                case_index=idx,
                user_input=user_input,
                ground_truth=ground_truth,
                output="",
                input_tokens=0,
                output_tokens=0,
                latency_ms=0.0,
                cost_usd=0.0,
            )

        results.append(result)

    return results
