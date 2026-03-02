# EvalSmith

**Local prompt regression runner for teams shipping LLM features.**

EvalSmith helps you detect silent prompt regressions before they reach production. It compares prompt versions, tracks hallucination deltas, measures cost per correct answer, and can fail CI if performance drops.

Designed for AI teams iterating weekly.

---

## Why EvalSmith Exists

If you're building with LLMs, you've probably experienced:

- A prompt tweak that silently reduced accuracy
- Switching models and breaking edge cases
- Higher costs without noticing
- No clear way to compare prompt versions
- Shipping based on "it feels better"

EvalSmith gives you a deterministic way to measure change.

---

## What It Does

- Compare multiple models using your own API keys
- Benchmark prompt versions against a dataset
- Track accuracy, hallucination rate, average latency, total cost, and cost per correct answer
- Highlight specific regression cases
- Output JSON reports for CI pipelines

No cloud. No accounts. Runs locally.

---

## Install

```bash
git clone https://github.com/yourname/evalsmith.git
cd evalsmith
pip install -r requirements.txt
```

Set your API keys:

```bash
export OPENAI_API_KEY=...
export ANTHROPIC_API_KEY=...
export GOOGLE_API_KEY=...
```

---

## Dataset Format

EvalSmith accepts CSV files. You define the input column and ground truth column.

```csv
question,answer
"What is the capital of France?","Paris"
"Who wrote 1984?","George Orwell"
```

---

## Basic Usage

Run a single prompt across multiple models:

```bash
evalsmith run \
  --models openai:gpt-4o,anthropic:claude-3-opus \
  --dataset tests.csv \
  --prompt prompt_v3.txt \
  --input question \
  --ground-truth answer
```

Example output:

```
------------------------------------------------
Model: gpt-4o
Accuracy: 84%
Hallucination Rate: 9%
Avg Latency: 1.3s
Total Cost: $0.42
Cost per Correct Answer: $0.006
------------------------------------------------
Model: claude-3-opus
Accuracy: 88%
Hallucination Rate: 5%
Avg Latency: 1.9s
Total Cost: $0.73
Cost per Correct Answer: $0.008
------------------------------------------------
```

---

## Compare Prompt Versions

```bash
evalsmith compare \
  --model openai:gpt-4o \
  --dataset tests.csv \
  --baseline prompt_v2.txt \
  --candidate prompt_v3.txt
```

Example diff:

```
Accuracy: +4%
Hallucination Rate: -2%
Latency: +11%
Cost: +9%

⚠️ 3 regressions detected:
- Case #12: Previously correct, now incorrect
- Case #34: New hallucinated entity detected
- Case #78: Latency spike +42%
```

---

## CI Integration

Fail your pipeline if a regression is detected:

```bash
evalsmith compare \
  --model openai:gpt-4o \
  --dataset tests.csv \
  --baseline prompt_v2.txt \
  --candidate prompt_v3.txt \
  --fail-on-regression \
  --output report.json
```

If thresholds are exceeded, EvalSmith exits with code 1. Designed to plug directly into GitHub Actions.

---

## Hallucination Detection

EvalSmith uses a lightweight entity-based heuristic:

1. Extract entities from ground truth
2. Compare against model output
3. Flag outputs containing unseen entities

It's not perfect — but it catches real production failures.

---

## Supported Providers

Bring your own API keys. Adapters are included for OpenAI, Anthropic, and Google. The adapter interface is extensible.

---

## Philosophy

EvalSmith is intentionally simple. It is not a hosted platform, a benchmark leaderboard, or a research framework. It is a guardrail — built for engineers who want to ship AI features with confidence.

---

## Who This Is For

- AI startups iterating on prompts weekly
- Teams switching models
- Engineers integrating LLM features into production systems

If you've ever thought *"Did this prompt change actually make things better?"* — EvalSmith is for you.

---

## Roadmap

- Threshold configuration per metric
- LLM-as-judge scoring mode
- More granular hallucination detection
- Cost trend tracking across runs

---

## Author

Built by Palguna Shetty. If you're building AI infrastructure and want to collaborate, reach out.