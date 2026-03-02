"""
Regression detection: compare baseline vs candidate run results.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from evalsmith.core.scoring import RunResult, ScoringReport


@dataclass
class RegressionCase:
    """A single case that regressed between baseline and candidate."""

    case_index: int
    user_input: str
    ground_truth: str
    baseline_output: str
    candidate_output: str
    reason: str  # Human-readable description of the regression type


@dataclass
class RegressionReport:
    """Full regression comparison between a baseline and candidate run."""

    baseline_model: str
    candidate_model: str

    baseline_accuracy: float
    candidate_accuracy: float
    accuracy_delta: float  # candidate - baseline (negative = regression)

    baseline_hallucination_rate: float
    candidate_hallucination_rate: float
    hallucination_delta: float  # candidate - baseline (positive = regression)

    baseline_avg_latency_ms: float
    candidate_avg_latency_ms: float
    latency_delta_ms: float

    baseline_total_cost: float
    candidate_total_cost: float
    cost_delta: float

    regressions: List[RegressionCase] = field(default_factory=list)

    @property
    def has_regression(self) -> bool:
        """True if accuracy dropped or hallucination rate increased."""
        return self.accuracy_delta < 0 or self.hallucination_delta > 0

    @property
    def regression_count(self) -> int:
        return len(self.regressions)


def detect_regressions(
    baseline_report: ScoringReport,
    candidate_report: ScoringReport,
) -> RegressionReport:
    """
    Compare baseline vs candidate ScoringReports and produce a RegressionReport.

    Identifies specific row-level regressions:
    - Previously correct → now incorrect
    - New hallucination introduced in candidate

    Args:
        baseline_report:  ScoringReport from the baseline prompt run.
        candidate_report: ScoringReport from the candidate prompt run.

    Returns:
        RegressionReport with metric deltas and per-case regression details.
    """
    # Build index maps from case_index → RunResult for O(1) lookup
    baseline_map = {r.case_index: r for r in baseline_report.results}
    candidate_map = {r.case_index: r for r in candidate_report.results}

    regression_cases: List[RegressionCase] = []

    all_indices = sorted(set(baseline_map) | set(candidate_map))

    for idx in all_indices:
        base = baseline_map.get(idx)
        cand = candidate_map.get(idx)

        if base is None or cand is None:
            # Mismatched datasets — skip gracefully
            continue

        reason: Optional[str] = None

        if base.is_correct and not cand.is_correct:
            reason = "Previously correct, now incorrect"
        elif not base.is_hallucinated and cand.is_hallucinated:
            if reason:
                reason += "; new hallucinated entity detected"
            else:
                reason = "New hallucinated entity detected"

        if reason:
            regression_cases.append(
                RegressionCase(
                    case_index=idx,
                    user_input=base.user_input,
                    ground_truth=base.ground_truth,
                    baseline_output=base.output,
                    candidate_output=cand.output,
                    reason=reason,
                )
            )

    accuracy_delta = candidate_report.accuracy - baseline_report.accuracy
    hallucination_delta = (
        candidate_report.hallucination_rate - baseline_report.hallucination_rate
    )
    latency_delta = candidate_report.avg_latency_ms - baseline_report.avg_latency_ms
    cost_delta = candidate_report.total_cost_usd - baseline_report.total_cost_usd

    return RegressionReport(
        baseline_model=baseline_report.model_key,
        candidate_model=candidate_report.model_key,
        baseline_accuracy=baseline_report.accuracy,
        candidate_accuracy=candidate_report.accuracy,
        accuracy_delta=accuracy_delta,
        baseline_hallucination_rate=baseline_report.hallucination_rate,
        candidate_hallucination_rate=candidate_report.hallucination_rate,
        hallucination_delta=hallucination_delta,
        baseline_avg_latency_ms=baseline_report.avg_latency_ms,
        candidate_avg_latency_ms=candidate_report.avg_latency_ms,
        latency_delta_ms=latency_delta,
        baseline_total_cost=baseline_report.total_cost_usd,
        candidate_total_cost=candidate_report.total_cost_usd,
        cost_delta=cost_delta,
        regressions=regression_cases,
    )
