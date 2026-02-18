# Chapter 12: Testing AI Systems

Code examples for evaluation pipelines, LLM-as-judge, A/B testing, and tiered evaluation strategies.

## File

**`testing_ai.py`** (818 lines) — Standard library only

## Key Classes

| Class | Purpose |
|-------|---------|
| `CodebaseAIMetrics` | Core metrics: response quality, context relevance, latency, cost |
| `EvaluationExample` / `EvaluationDataset` | Typed evaluation examples with expected outputs and metadata |
| `EvaluationResult` / `EvaluationPipeline` | Pluggable evaluation pipeline with multiple evaluator support |
| `LLMJudge` | LLM-as-judge evaluation with configurable criteria and rubrics |
| `ContextABTest` | Statistical A/B testing with significance calculation |
| `TieredEvaluation` | Three-tier evaluation strategy: fast checks → model grading → human review |
| `MatchRateEvaluator` | Simple keyword/regex match evaluator |
| `VariantRouter` | Traffic routing for A/B test variants |

## Key Functions

| Function | Purpose |
|----------|---------|
| `calibrated_evaluation()` | Runs evaluation with baseline comparison for calibration |
| `diagnose_user_metric_mismatch()` | Diagnoses when automated metrics disagree with user satisfaction |

## Running

```bash
python testing_ai.py
```

Runs examples of evaluation datasets, pipeline execution, LLM-as-judge, A/B testing, and tiered evaluation.

## CodebaseAI Version

**v1.1.0** — Adds evaluation pipeline, metrics tracking, and A/B testing infrastructure.
