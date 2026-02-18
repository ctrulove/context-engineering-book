# Chapter 10: Multi-Agent Systems

Code examples for query routing, multi-agent orchestration, circuit breakers, and specialist agents.

## File

**`multi_agent.py`** (1,370 lines) — Standard library only

## Key Classes

| Class | Purpose |
|-------|---------|
| `QueryComplexity` | Enum: SIMPLE, MODERATE, COMPLEX, SPECIALIST |
| `ComplexityClassifier` | Routes queries to appropriate agent configurations |
| `CircuitBreaker` | Prevents cascading failures with failure counting and recovery |
| `Orchestrator` | Coordinates specialist agents with topological sort and dependency resolution |
| `ResourceManager` | Thread-safe resource allocation with timeouts |
| `OrchestratorWithTimeout` | Orchestrator with per-agent and total timeout budgets |
| `SearchAgent` / `TestAgent` / `ExplainAgent` | Specialist agents with domain-specific capabilities |
| `SingleAgent` | Baseline single-agent for comparison with multi-agent approach |
| `CodebaseAI` | **CodebaseAI v0.9.0** — complexity-routed multi-agent system |

## Key Functions

| Function | Purpose |
|----------|---------|
| `execute_agent_with_validation()` | Agent execution with output validation |
| `debug_orchestration()` | Diagnostic trace of agent execution, timing, and dependencies |

## Running

```bash
python multi_agent.py
```

Runs examples of complexity classification, orchestration with dependencies, circuit breaker behavior, and single-vs-multi comparison.

## CodebaseAI Version

**v0.9.0** — Adds complexity-based routing, specialist agents, and orchestration with circuit breakers.
