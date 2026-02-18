# Chapter 1: What Is Context Engineering?

Code examples for understanding what context is and why every token matters.

## File

**`context_basics.py`** (316 lines) — Standard library only

## Key Classes

| Class | Purpose |
|-------|---------|
| `ContextComponent` | Models a single context component (system prompt, history, documents, tools) with token estimation |
| `AttentionBudget` | Demonstrates the attention budget concept — allocating tokens across components |
| `WorkingMemoryAnalogy` | Maps LLM context to human working memory (7±2 chunks) |
| `ContextEngineeringWorkflow` | Shows the engineer's workflow: define → measure → optimize → validate |
| `SimpleCodebaseAI` | **CodebaseAI v0.1.0** — paste code + ask a question (simplest possible version) |

## Key Functions

| Function | Purpose |
|----------|---------|
| `github_copilot_context_pattern()` | Real-world context pattern from GitHub Copilot |
| `notion_ai_context_pattern()` | Real-world context pattern from Notion AI |
| `sk_telecom_rag_pattern()` | Enterprise RAG context pattern from SK Telecom |

## Running

```bash
python context_basics.py
```

Runs all usage examples showing context assembly, budget allocation, and cost estimation.

## CodebaseAI Version

**v0.1.0** — Basic code + question pattern. No history, no retrieval, no tools.
