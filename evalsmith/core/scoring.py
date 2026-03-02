"""
Scoring system: accuracy, hallucination rate, latency aggregation.
"""

from dataclasses import dataclass, field
from typing import List

from evalsmith.core.hallucination import is_hallucinated as _is_hallucinated


@dataclass
class RunResult:
    """Holds the per-row result of a single model inference."""

    case_index: int
    user_input: str
    ground_truth: str
    output: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    is_correct: bool = field(init=False)
    hallucinated: bool = field(init=False)

    def __post_init__(self) -> None:
        self.is_correct = exact_match(self.output, self.ground_truth)
        self.hallucinated = _is_hallucinated(
            self.output, self.ground_truth, self.user_input
        )


@dataclass
class ScoringReport:
    """Aggregated metrics for a complete run."""

    model_key: str
    total_cases: int
    correct_count: int
    hallucinated_count: int
    total_cost_usd: float
    avg_latency_ms: float
    results: List[RunResult] = field(repr=False)

    @property
    def accuracy(self) -> float:
        """Fraction of cases with an exact match (0.0 – 1.0)."""
        if self.total_cases == 0:
            return 0.0
        return self.correct_count / self.total_cases

    @property
    def hallucination_rate(self) -> float:
        """Fraction of outputs that contain new entities (0.0 – 1.0)."""
        if self.total_cases == 0:
            return 0.0
        return self.hallucinated_count / self.total_cases

    @property
    def cost_per_correct(self) -> float:
        if self.correct_count == 0:
            return 0.0
        return self.total_cost_usd / self.correct_count


def exact_match(output: str, ground_truth: str) -> bool:
    """Case-insensitive, whitespace-stripped exact match."""
    return output.strip().lower() == ground_truth.strip().lower()


def score_results(model_key: str, results: List[RunResult]) -> ScoringReport:
    """
    Aggregate a list of RunResult objects into a ScoringReport.

    Args:
        model_key: Identifier like "openai:gpt-4o".
        results:   List of per-row RunResult objects.

    Returns:
        ScoringReport with accuracy, hallucination rate, cost, and latency.
    """
    if not results:
        return ScoringReport(
            model_key=model_key,
            total_cases=0,
            correct_count=0,
            hallucinated_count=0,
            total_cost_usd=0.0,
            avg_latency_ms=0.0,
            results=[],
        )

    correct_count = sum(1 for r in results if r.is_correct)
    hallucinated_count = sum(1 for r in results if r.hallucinated)
    total_cost = sum(r.cost_usd for r in results)
    avg_latency = sum(r.latency_ms for r in results) / len(results)

    return ScoringReport(
        model_key=model_key,
        total_cases=len(results),
        correct_count=correct_count,
        hallucinated_count=hallucinated_count,
        total_cost_usd=total_cost,
        avg_latency_ms=avg_latency,
        results=results,
    )
