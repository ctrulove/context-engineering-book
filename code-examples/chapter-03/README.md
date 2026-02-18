# Chapter 3: The Engineering Mindset

Code examples for applying software engineering practices to AI development.

## File

**`engineering_mindset.py`** (687 lines) — Standard library only

## Key Classes

| Class | Purpose |
|-------|---------|
| `PromptVersionControl` | Version-tracks prompt changes with diffs and rollback |
| `ReproducibilityTracking` | Records full context snapshots for reproducible experiments |
| `SystematicDebuggingProcess` | 6-step debugging methodology (observe → hypothesize → test → ...) |
| `ChangeOneThingRule` | Enforces single-variable testing for prompt changes |
| `DebuggingDiaryExample` | Structured debugging diary with observations and outcomes |
| `TestingAISystems` | Basic evaluation framework with assertion-based tests |
| `EngineeredCodebaseAI` | **CodebaseAI v0.3.0** — adds version control, debugging, testing |
| `DocumentationTemplate` | Templates for documenting AI system decisions |
| `AntiPatterns` | Common mistakes: prompt roulette, untested changes, cargo cult |

## Key Functions

| Function | Purpose |
|----------|---------|
| `binary_search_prompt_issue()` | Binary search to isolate which prompt section causes a failure |

## Running

```bash
python engineering_mindset.py
```

Runs examples of version control, reproducibility tracking, systematic debugging, and anti-pattern detection.

## CodebaseAI Version

**v0.3.0** — Adds prompt version control, debugging process, and evaluation framework.
