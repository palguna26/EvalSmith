"""
EvalSmith CLI entry point.

Commands:
  evalsmith run     — Run one or more models against a dataset with a prompt.
  evalsmith compare — Compare a baseline vs candidate prompt for regressions.
"""

import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

import click
from rich.console import Console
from rich.table import Table
from rich import box

from evalsmith.adapters.base import BaseModelAdapter
from evalsmith.core.runner import load_dataset, run_model
from evalsmith.core.scoring import score_results, ScoringReport
from evalsmith.core.regression import detect_regressions, RegressionReport

console = Console()
logging.basicConfig(level=logging.WARNING, format="%(levelname)s  %(message)s")


# ──────────────────────────────────────────────────────────────────────────────
# Adapter factory
# ──────────────────────────────────────────────────────────────────────────────

def _build_adapter(model_key: str) -> BaseModelAdapter:
    """
    Parse a "provider:model" string and return the appropriate adapter.

    Raises click.BadParameter on unknown provider.
    """
    if ":" not in model_key:
        raise click.BadParameter(
            f"Model key must be in 'provider:model' format, got: {model_key!r}"
        )
    provider, model = model_key.split(":", 1)
    provider = provider.lower()

    if provider == "openai":
        from evalsmith.adapters.openai_adapter import OpenAIAdapter
        return OpenAIAdapter(model)
    elif provider == "anthropic":
        from evalsmith.adapters.anthropic_adapter import AnthropicAdapter
        return AnthropicAdapter(model)
    elif provider == "google":
        from evalsmith.adapters.gemini_adapter import GeminiAdapter
        return GeminiAdapter(model)
    else:
        raise click.BadParameter(
            f"Unknown provider '{provider}'. Supported: openai, anthropic, google"
        )


def _read_prompt(prompt_path: str) -> str:
    p = Path(prompt_path)
    if not p.exists():
        raise click.BadParameter(f"Prompt file not found: {prompt_path}")
    return p.read_text(encoding="utf-8")


# ──────────────────────────────────────────────────────────────────────────────
# Rich output helpers
# ──────────────────────────────────────────────────────────────────────────────

def _print_scoring_report(report: ScoringReport) -> None:
    """Print a formatted scoring report table to the terminal."""
    table = Table(
        title=f"Results — [bold cyan]{report.model_key}[/bold cyan]",
        box=box.ROUNDED,
        show_lines=False,
    )
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    table.add_row("Total cases", str(report.total_cases))
    table.add_row("Correct", str(report.correct_count))
    table.add_row(
        "Accuracy",
        f"[green]{report.accuracy:.1%}[/green]" if report.accuracy >= 0.8
        else f"[red]{report.accuracy:.1%}[/red]",
    )
    table.add_row(
        "Hallucination rate",
        f"[red]{report.hallucination_rate:.1%}[/red]" if report.hallucination_rate > 0
        else "[green]0.0%[/green]",
    )
    table.add_row("Avg latency", f"{report.avg_latency_ms:.0f} ms")
    table.add_row("Total cost", f"${report.total_cost_usd:.6f}")
    table.add_row("Cost / correct", f"${report.cost_per_correct:.6f}")

    console.print(table)


def _print_regression_report(report: RegressionReport) -> None:
    """Print a regression comparison summary."""
    # Delta table
    table = Table(title="Regression Summary", box=box.ROUNDED)
    table.add_column("Metric", style="bold")
    table.add_column("Baseline", justify="right")
    table.add_column("Candidate", justify="right")
    table.add_column("Δ", justify="right")

    def delta_color(val: float, higher_is_bad: bool = True) -> str:
        is_bad = val > 0 if higher_is_bad else val < 0
        color = "red" if is_bad else ("green" if val != 0 else "white")
        sign = "+" if val > 0 else ""
        return f"[{color}]{sign}{val:.4f}[/{color}]"

    table.add_row(
        "Accuracy",
        f"{report.baseline_accuracy:.1%}",
        f"{report.candidate_accuracy:.1%}",
        delta_color(report.accuracy_delta, higher_is_bad=False),
    )
    table.add_row(
        "Hallucination rate",
        f"{report.baseline_hallucination_rate:.1%}",
        f"{report.candidate_hallucination_rate:.1%}",
        delta_color(report.hallucination_delta, higher_is_bad=True),
    )
    table.add_row(
        "Avg latency (ms)",
        f"{report.baseline_avg_latency_ms:.0f}",
        f"{report.candidate_avg_latency_ms:.0f}",
        delta_color(report.latency_delta_ms, higher_is_bad=True),
    )
    table.add_row(
        "Total cost ($)",
        f"${report.baseline_total_cost:.6f}",
        f"${report.candidate_total_cost:.6f}",
        delta_color(report.cost_delta, higher_is_bad=True),
    )
    console.print(table)

    if report.regressions:
        console.print(
            f"\n[bold yellow]⚠️  {report.regression_count} regression(s) detected:[/bold yellow]"
        )
        for reg in report.regressions:
            console.print(f"  [red]•[/red] Case #{reg.case_index}: {reg.reason}")
    else:
        console.print("\n[bold green]✅ No regressions detected.[/bold green]")


def _report_to_dict(report: ScoringReport) -> dict:
    """Serialize a ScoringReport to a JSON-serializable dict."""
    return {
        "model_key": report.model_key,
        "total_cases": report.total_cases,
        "correct_count": report.correct_count,
        "accuracy": report.accuracy,
        "hallucination_rate": report.hallucination_rate,
        "avg_latency_ms": report.avg_latency_ms,
        "total_cost_usd": report.total_cost_usd,
        "cost_per_correct_usd": report.cost_per_correct,
        "results": [
            {
                "case_index": r.case_index,
                "user_input": r.user_input,
                "ground_truth": r.ground_truth,
                "output": r.output,
                "is_correct": r.is_correct,
                "hallucinated": r.hallucinated,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "latency_ms": r.latency_ms,
                "cost_usd": r.cost_usd,
            }
            for r in report.results
        ],
    }


def _regression_to_dict(report: RegressionReport) -> dict:
    return {
        "baseline_model": report.baseline_model,
        "candidate_model": report.candidate_model,
        "accuracy_delta": report.accuracy_delta,
        "hallucination_delta": report.hallucination_delta,
        "latency_delta_ms": report.latency_delta_ms,
        "cost_delta_usd": report.cost_delta,
        "has_regression": report.has_regression,
        "regression_count": report.regression_count,
        "regressions": [
            {
                "case_index": r.case_index,
                "reason": r.reason,
                "user_input": r.user_input,
                "ground_truth": r.ground_truth,
                "baseline_output": r.baseline_output,
                "candidate_output": r.candidate_output,
            }
            for r in report.regressions
        ],
    }


# ──────────────────────────────────────────────────────────────────────────────
# CLI definition
# ──────────────────────────────────────────────────────────────────────────────

@click.group()
@click.version_option("0.1.0", prog_name="evalsmith")
def cli() -> None:
    """EvalSmith — local prompt regression runner for LLM features."""


@cli.command("run")
@click.option(
    "--models",
    required=True,
    help=(
        "Comma-separated list of provider:model pairs to run. "
        "Example: openai:gpt-4o,anthropic:claude-3-haiku"
    ),
)
@click.option("--dataset", required=True, help="Path to CSV dataset file.")
@click.option("--prompt", required=True, help="Path to prompt template file.")
@click.option("--input", "input_col", required=True, help="CSV column for model inputs.")
@click.option("--ground-truth", "gt_col", required=True, help="CSV column for expected outputs.")
@click.option("--output", "output_path", default=None, help="Optional path to save JSON report.")
@click.option("--verbose", is_flag=True, default=False, help="Enable verbose logging.")
def run_command(
    models: str,
    dataset: str,
    prompt: str,
    input_col: str,
    gt_col: str,
    output_path: Optional[str],
    verbose: bool,
) -> None:
    """Run one or more models against a dataset and report scores."""
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        model_keys = [m.strip() for m in models.split(",") if m.strip()]
        prompt_text = _read_prompt(prompt)
        data = load_dataset(dataset, input_col, gt_col)
    except (FileNotFoundError, KeyError, click.BadParameter) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        sys.exit(1)

    all_reports: List[dict] = []

    for model_key in model_keys:
        console.rule(f"[bold blue]{model_key}[/bold blue]")
        try:
            adapter = _build_adapter(model_key)
        except (EnvironmentError, click.BadParameter) as exc:
            console.print(f"[red]Error:[/red] {exc}")
            sys.exit(1)

        results = run_model(adapter, model_key, prompt_text, data)
        report = score_results(model_key, results)
        _print_scoring_report(report)
        all_reports.append(_report_to_dict(report))

    if output_path:
        Path(output_path).write_text(
            json.dumps(all_reports if len(all_reports) > 1 else all_reports[0], indent=2),
            encoding="utf-8",
        )
        console.print(f"\n[dim]Report saved to {output_path}[/dim]")


@cli.command("compare")
@click.option("--model", required=True, help="Model to use, e.g. openai:gpt-4o.")
@click.option("--dataset", required=True, help="Path to CSV dataset file.")
@click.option("--baseline", required=True, help="Path to baseline prompt template file.")
@click.option("--candidate", required=True, help="Path to candidate prompt template file.")
@click.option("--input", "input_col", required=True, help="CSV column for model inputs.")
@click.option("--ground-truth", "gt_col", required=True, help="CSV column for expected outputs.")
@click.option(
    "--fail-on-regression",
    is_flag=True,
    default=False,
    help="Exit with code 1 if accuracy drops or hallucination rate increases.",
)
@click.option("--output", "output_path", default=None, help="Optional path to save JSON report.")
@click.option("--verbose", is_flag=True, default=False, help="Enable verbose logging.")
def compare_command(
    model: str,
    dataset: str,
    baseline: str,
    candidate: str,
    input_col: str,
    gt_col: str,
    fail_on_regression: bool,
    output_path: Optional[str],
    verbose: bool,
) -> None:
    """Compare a baseline and candidate prompt for regressions on the same model."""
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        baseline_text = _read_prompt(baseline)
        candidate_text = _read_prompt(candidate)
        data = load_dataset(dataset, input_col, gt_col)
    except (FileNotFoundError, KeyError, click.BadParameter) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        sys.exit(1)

    try:
        adapter_baseline = _build_adapter(model)
        adapter_candidate = _build_adapter(model)
    except (EnvironmentError, click.BadParameter) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        sys.exit(1)

    console.rule("[bold blue]Running baseline[/bold blue]")
    baseline_results = run_model(adapter_baseline, model, baseline_text, data)
    baseline_report = score_results(f"{model} (baseline)", baseline_results)
    _print_scoring_report(baseline_report)

    console.rule("[bold blue]Running candidate[/bold blue]")
    candidate_results = run_model(adapter_candidate, model, candidate_text, data)
    candidate_report = score_results(f"{model} (candidate)", candidate_results)
    _print_scoring_report(candidate_report)

    console.rule("[bold magenta]Regression Analysis[/bold magenta]")
    regression_report = detect_regressions(baseline_report, candidate_report)
    _print_regression_report(regression_report)

    if output_path:
        payload = {
            "baseline": _report_to_dict(baseline_report),
            "candidate": _report_to_dict(candidate_report),
            "regression": _regression_to_dict(regression_report),
        }
        Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"\n[dim]Report saved to {output_path}[/dim]")

    if fail_on_regression and regression_report.has_regression:
        console.print(
            "\n[bold red]--fail-on-regression triggered. Exiting with code 1.[/bold red]"
        )
        sys.exit(1)


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
