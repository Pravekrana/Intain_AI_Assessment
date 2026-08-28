# AI Development Log

## Tools used
OpenAI Codex was used as an agentic engineering assistant to inspect the assessment, design the system, write the code, and verify reproducibility.

## Representative prompts
- Read the challenge PDF deeply and build a senior-scientist quality prototype.
- Produce the required submission assets and form text.

## Accepted outputs
The implemented design uses non-LLM ML models, time-aware validation, deterministic profiling checks, scenario simulation, and grounded reviewer-note generation.

## Rejected or corrected outputs
Dependency-heavy approaches were rejected because the local environment did not include scikit-learn or plotting libraries. The final implementation uses NumPy/Pandas to keep the project runnable today. Any LLM narrative that would assert a final credit decision is rejected; the copilot output is labeled as a recommendation for human review.

## Human review process
A reviewer should inspect validation metrics, high-anomaly examples, scenario assumptions, and generated reviewer notes before taking action.

## Approximate AI-generated code share
Initial prototype code was agent-generated, then constrained for reproducibility, leakage control, and assessment fit.

## Lessons learned
For finance workflows, LLMs are strongest when grounded in model evidence, rules, and dictionaries. They should support review, not replace measurable predictive modeling.
