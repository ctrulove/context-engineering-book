# Chapter 4: System Prompts That Actually Work

Code examples for designing effective system prompts using the four-component framework.

## File

**`system_prompts.py`** (704 lines) — Standard library only

## Key Classes

| Class | Purpose |
|-------|---------|
| `SystemPromptFailures` | Common failure modes: contradictory, vague, kitchen-sink prompts |
| `FourComponents` | The four-component framework: Role, Context, Instructions, Constraints |
| `ProductionCodeReviewPrompt` | Complete production-grade code review prompt example |
| `RoleDefinition` | How to define effective roles with expertise and perspective |
| `ContextBoundaries` | Setting knowledge boundaries and trust levels |
| `InstructionsAsDecisionTrees` | Structuring instructions as decision trees, not flat lists |
| `ConstraintSpecification` | Defining testable constraints with verification |
| `StructuredOutput` | Formatting output specifications within system prompts |
| `DynamicVsStaticComponents` | Managing static vs request-time dynamic prompt sections |
| `CodebaseAISystemPrompts` | **CodebaseAI v0.3.1** — production system prompts |
| `DebugSystemPrompts` | Diagnostic tools for prompt issues |
| `SystemPromptChecklist` | Pre-deployment checklist for system prompt quality |

## Running

```bash
python system_prompts.py
```

Runs examples of the four-component framework, dynamic assembly, and prompt debugging.

## CodebaseAI Version

**v0.3.1** — Adds structured system prompts with four-component design.
