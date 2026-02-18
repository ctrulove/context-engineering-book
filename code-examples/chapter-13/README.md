# Chapter 13: Debugging and Observability

Code examples for structured logging, distributed tracing, alerting, failure pattern detection, and incident response.

## File

**`debugging_observability.py`** (1,581 lines) — Standard library only

## Key Classes

| Class | Purpose |
|-------|---------|
| `StructuredLogger` | JSON-structured logging with AI-specific fields |
| `Span` / `DistributedTracer` | Distributed tracing with parent-child span trees |
| `ContextSnapshotStore` | Stores full context snapshots for replay and comparison |
| `RequestObserver` | Observes request lifecycle: latency, tokens, quality |
| `MetricsCollector` | Statistical aggregation (p50, p95, p99, stdev) |
| `AIObservabilityStack` | Complete observability stack combining all components |
| `AlertRule` / `Alert` / `AlertManager` | Dynamic threshold alerting with correlation windows |
| `FailurePattern` / `FailurePatternDetector` | Automated detection of 6 common AI failure patterns |
| `PipelineInvestigator` | Step-by-step pipeline investigation with recommendations |
| `DriftDetector` | Baseline comparison using n-gram similarity |
| `IntermittentFailureAnalyzer` | Multi-trial statistical analysis for flaky failures |
| `IncidentAlert` / `IncidentResponder` | Incident response with severity classification and runbook links |

## Failure Patterns Covered

1. Context Rot — quality degrades as context grows
2. Retrieval Miss — relevant documents not found
3. Hallucination — model generates unsupported claims
4. Tool Call Failures — tool errors or timeouts
5. Cascade Failures — one component failure triggers others
6. Prompt Injection — malicious input manipulation

## Running

```bash
python debugging_observability.py
```

Runs 11 self-contained examples: structured logging, tracing, snapshots, metrics, alerts, failure detection, drift analysis, intermittent failures, incident response, and complete observability stack.

## Related Appendix

See [Appendix C: Debugging Cheat Sheet](../../chapters/appendices/appendix-c-debugging-cheat-sheet.md) for symptom-based quick reference and runbook templates.

## CodebaseAI Version

**v1.2.0** — Adds observability stack, alert management, failure pattern detection, and incident response.
