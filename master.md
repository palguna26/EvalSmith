You are a senior AI infrastructure engineer.

Build a complete, production-quality Python CLI project called **EvalSmith**.

EvalSmith is a local, model-agnostic prompt regression runner for teams shipping LLM features.

The goal is NOT hype, research, or benchmark generation.
The goal is a clean, minimal, production-aware tool that detects prompt regressions before deployment.

------------------------------------------------------------
CORE REQUIREMENTS
------------------------------------------------------------

1. Runs 100% locally.
2. Users bring their own API keys via environment variables.
3. Model-agnostic adapter architecture.
4. Supports:
   - Running prompts across multiple models
   - Comparing prompt versions
   - Regression detection
   - Cost tracking
   - Hallucination detection (lightweight heuristic)
5. CLI-first design (no web UI).
6. CI-friendly:
   - --output report.json
   - --fail-on-regression (exit code 1 if regression detected)

------------------------------------------------------------
SUPPORTED PROVIDERS
------------------------------------------------------------

Adapters must be implemented for:

- OpenAI
- Anthropic
- Google (Gemini)

Each adapter must:
- Implement a common BaseModelAdapter interface
- Return:
  - model output text
  - input token count
  - output token count
  - latency

API keys are read from:
- OPENAI_API_KEY
- ANTHROPIC_API_KEY
- GOOGLE_API_KEY

------------------------------------------------------------
PROJECT STRUCTURE (CREATE EXACTLY)
------------------------------------------------------------

evalsmith/
│
├── adapters/
│   ├── base.py
│   ├── openai_adapter.py
│   ├── anthropic_adapter.py
│   ├── gemini_adapter.py
│
├── core/
│   ├── runner.py
│   ├── regression.py
│   ├── scoring.py
│   ├── hallucination.py
│   ├── cost.py
│
├── cli.py
├── config.py
├── requirements.txt
└── README.md

------------------------------------------------------------
CLI DESIGN
------------------------------------------------------------

Command 1: Run models

evalsmith run \
  --models openai:gpt-4o,anthropic:claude-3-opus \
  --dataset tests.csv \
  --prompt prompt_v3.txt \
  --input question \
  --ground-truth answer

Command 2: Compare prompts

evalsmith compare \
  --model openai:gpt-4o \
  --dataset tests.csv \
  --baseline prompt_v2.txt \
  --candidate prompt_v3.txt \
  --input question \
  --ground-truth answer \
  --fail-on-regression \
  --output report.json

------------------------------------------------------------
DATASET FORMAT
------------------------------------------------------------

CSV file.

Example:

question,answer
"What is the capital of France?","Paris"
"Who wrote 1984?","George Orwell"

User specifies:
- input column
- ground truth column

------------------------------------------------------------
SCORING SYSTEM
------------------------------------------------------------

Implement:

1. Accuracy
   - Exact match (case-insensitive)
   - Strip whitespace

2. Hallucination rate
   - Extract entities from ground truth (basic regex-based capitalized word heuristic)
   - If output contains new capitalized entities not present in ground truth → flag
   - Report % of flagged outputs

3. Latency
   - Measure per request
   - Report average latency

4. Cost tracking
   - Use a COST_TABLE in config.py
   - Calculate cost from token usage
   - Report:
     - Total cost
     - Cost per correct answer

------------------------------------------------------------
REGRESSION LOGIC
------------------------------------------------------------

When comparing baseline vs candidate:

- Compute metric deltas:
  - Accuracy change
  - Hallucination change
  - Latency change
  - Cost change

- Identify specific cases where:
  - Previously correct → now incorrect
  - Hallucination newly introduced

Print structured regression summary:

⚠️ 3 regressions detected:
- Case #12: Previously correct, now incorrect
- Case #34: New hallucinated entity detected

If --fail-on-regression is passed and:
- Accuracy drops OR
- Hallucination rate increases

Exit with code 1.

------------------------------------------------------------
CODE QUALITY REQUIREMENTS
------------------------------------------------------------

- Clean separation of concerns
- No global state
- Typed functions (use type hints)
- Proper error handling
- Clear logging output
- Modular design
- No unnecessary dependencies
- Production-style code (not tutorial style)

------------------------------------------------------------
README REQUIREMENTS
------------------------------------------------------------

Write a clean, professional README with:

- Clear positioning (prompt regression runner)
- Installation instructions
- CLI examples
- CI integration example
- Short philosophy section
- No hype language

------------------------------------------------------------
IMPORTANT CONSTRAINTS
------------------------------------------------------------

- Do NOT include a web UI.
- Do NOT include benchmark scraping.
- Do NOT include eval generation.
- Do NOT exaggerate claims.
- Focus on being useful for AI startups shipping weekly.

------------------------------------------------------------
OUTPUT FORMAT
------------------------------------------------------------

Output all files with proper directory structure and complete code.

This should be ready to run after:
pip install -r requirements.txt

Produce production-level code, not placeholders.