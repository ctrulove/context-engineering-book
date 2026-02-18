# Chapter 2: The Context Window

Code examples for understanding context window limits, position effects, and context rot.

## File

**`context_window.py`** (600 lines) — Standard library only

## Key Classes

| Class | Purpose |
|-------|---------|
| `TokenizationBasics` | Demonstrates token estimation (4 chars ≈ 1 token) |
| `ContextAnalyzer` | Breaks down token usage across context components |
| `TypicalProductionAllocation` | Shows the 70% rule for context window budgeting |
| `LostInTheMiddle` | Tests how answer position affects retrieval accuracy |
| `ContextRot` | Measures quality degradation as context grows |
| `ContextAwareCodebaseAI` | **CodebaseAI v0.2.0** — adds context-aware file selection |
| `ContextWindowDebugging` | Diagnostic tools for context overflow issues |
| `ConstraintsShapeDesign` | Engineering principle: constraints drive better design |
| `ResourceManagementMindset` | Maps token management to traditional resource management |
| `ContextTradeoffs` | Analyzes precision vs recall vs cost trade-offs |

## Running

```bash
python context_window.py
```

Runs examples showing token estimation, position effects, context rot measurement, and budget analysis.

## CodebaseAI Version

**v0.2.0** — Adds context-aware file selection and token budgeting.
