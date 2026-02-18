# Chapter 14: Security and Safety

Code examples for input validation, output filtering, action gating, prompt injection defense, and security testing.

## File

**`security_safety.py`** (1,427 lines) — Standard library only

## Key Classes

| Class | Purpose |
|-------|---------|
| `InputValidator` | Multi-layer input validation: length, injection patterns, encoding attacks |
| `OutputValidator` | Output filtering: PII detection, sensitive data, hallucination markers |
| `ActionGate` | Risk-based action gating with approval workflows |
| `SystemPromptProtection` | Defends against system prompt extraction attempts |
| `TenantIsolatedRetriever` | Multi-tenant retrieval with strict namespace isolation |
| `SensitiveDataFilter` | Redacts PII, API keys, and credentials from context and output |
| `InputGuardrails` / `OutputGuardrails` | Composable guardrail pipelines (chain multiple validators) |
| `RefusalHandler` | Graceful refusal with explanations and alternatives |
| `ContextIsolator` | Isolates untrusted content within context assembly |
| `BehavioralRateLimiter` | Detects and limits suspicious behavioral patterns |
| `SecurityTestSuite` | Automated security testing with attack categories |
| `MultiTurnSecurityTester` | Tests multi-turn attack strategies (e.g., Crescendo attacks) |

## Key Functions

| Function | Purpose |
|----------|---------|
| `build_secure_prompt()` | Assembles context with defense-in-depth layering |
| `run_security_regression()` | Regression testing against known attack vectors |

## Running

```bash
python security_safety.py
```

Runs 9 self-contained examples: input validation, output validation, action gating, prompt protection, tenant isolation, guardrail pipelines, context isolation, behavioral rate limiting, and security test suites.

## CodebaseAI Version

**v1.3.0** — Adds defense-in-depth security: input validation, output filtering, action gating, tenant isolation, and automated security testing.
