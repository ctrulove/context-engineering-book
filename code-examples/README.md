# Code Examples

Standalone Python files for each chapter of *Context Engineering: Building Reliable AI Systems*. Each file extracts the chapter's code into a single runnable module with proper imports, docstrings, and section comments.

## Quick Start

```bash
# Most files use standard library only — just run them:
python chapter-01/context_basics.py

# For chapters with optional dependencies (6, 7, 8):
pip install -r requirements.txt
python chapter-06/rag_fundamentals.py
```

## Chapters

| Chapter | File | Lines | Key Classes / Patterns |
|---------|------|------:|----------------------|
| 1. What Is Context Engineering? | `chapter-01/context_basics.py` | 316 | ContextComponent, AttentionBudget, WorkingMemoryAnalogy, SimpleCodebaseAI |
| 2. The Context Window | `chapter-02/context_window.py` | 600 | ContextAnalyzer, LostInTheMiddle, ContextRot, ContextWindowDebugging |
| 3. The Engineering Mindset | `chapter-03/engineering_mindset.py` | 687 | PromptVersionControl, SystematicDebuggingProcess, EngineeredCodebaseAI |
| 4. System Prompts That Actually Work | `chapter-04/system_prompts.py` | 704 | FourComponents, ProductionCodeReviewPrompt, DynamicVsStaticComponents |
| 5. Managing Conversation History | `chapter-05/conversation_history.py` | 573 | SlidingWindowMemory, SummarizingMemory, TieredMemory, DecisionTracker |
| 6. RAG Fundamentals | `chapter-06/rag_fundamentals.py` | 873 | RecursiveTextSplitter, CodebaseRAG, hybrid search (RRF), evaluation pipeline |
| 7. Advanced Retrieval | `chapter-07/advanced_retrieval.py` | 744 | RerankedRAG, CodebaseRAGv2, query expansion, context compression |
| 8a. Tool Use and Function Calling | `chapter-08/tool_use.py` | 614 | CodebaseTools, DynamicToolRegistry, CachingToolExecutor, AgenticCodebaseAI |
| 8b. MCP Server | `chapter-08/codebase_mcp_server.py` | 186 | MCP server with read_file, search_code, list_files tools |
| 9. Memory and Persistence | `chapter-09/memory_persistence.py` | 1,523 | MemoryStore, MemoryExtractor, MemoryPruner, PrivacyControls, SQLite persistence |
| 10. Multi-Agent Systems | `chapter-10/multi_agent.py` | 1,370 | Orchestrator, ComplexityClassifier, CircuitBreaker, specialist agents |
| 11. Designing for Production | `chapter-11/production_design.py` | 1,507 | GracefulContextBuilder, ContextCache, TokenRateLimiter, ModelFallbackChain, CostTracker |
| 12. Testing AI Systems | `chapter-12/testing_ai.py` | 818 | EvaluationPipeline, LLMJudge, ContextABTest, TieredEvaluation |
| 13. Debugging and Observability | `chapter-13/debugging_observability.py` | 1,581 | AIObservabilityStack, DistributedTracer, AlertManager, FailurePatternDetector, IncidentResponder |
| 14. Security and Safety | `chapter-14/security_safety.py` | 1,427 | InputValidator, OutputValidator, ActionGate, SystemPromptProtection, SecurityTestSuite |

**Total: 13,523 lines across 15 files in 14 directories.**

Chapter 15 is a reflective capstone with no code.

## How to Use These Files

Each file is self-contained. You can:

1. **Read alongside the chapter** — section comments map directly to chapter sections
2. **Run directly** — `python chapter-05/conversation_history.py` executes the usage examples at the bottom of each file
3. **Import classes** — `from chapter_05.conversation_history import TieredMemory`
4. **Adapt for production** — replace placeholder stubs (marked with `# Placeholder`) with your LLM client, vector database, etc.

## Dependencies

Chapters 1–5 and 9–14 use the **standard library only** — no installation required.

Chapters 6, 7, and 8 have optional external dependencies for production features:

| Package | Chapters | Purpose |
|---------|----------|---------|
| `sentence-transformers` | 6, 7 | Embedding generation |
| `chromadb` | 6, 7 | Vector database |
| `scikit-learn` | 6 | Cosine similarity |
| `rank-bm25` | 6 | BM25 keyword search |
| `llmlingua` | 7 | Context compression |
| `mcp` | 8 | Model Context Protocol server |
| `anthropic` | 6, 7, 8 | LLM API calls |

All optional dependencies are wrapped in try/except blocks — files run without them using mock implementations.

See `requirements.txt` for the complete dependency list.

## CodebaseAI Progression

The files follow a single evolving example across the book:

```
v0.1.0 (Ch 1)  → v0.2.0 (Ch 2)  → v0.3.0 (Ch 3)  → v0.3.1 (Ch 4)
    → v0.4.0 (Ch 5)  → v0.5.0 (Ch 6)  → v0.6.0 (Ch 7)  → v0.7.0 (Ch 8)
    → v0.8.0 (Ch 9)  → v0.9.0 (Ch 10) → v1.0.0 (Ch 11) → v1.1.0 (Ch 12)
    → v1.2.0 (Ch 13) → v1.3.0 (Ch 14)
```

## File Structure

```
code-examples/
├── README.md                          ← This file
├── requirements.txt                   ← All external dependencies
├── chapter-01/
│   ├── README.md
│   └── context_basics.py              (316 lines)
├── chapter-02/
│   ├── README.md
│   └── context_window.py              (600 lines)
├── chapter-03/
│   ├── README.md
│   └── engineering_mindset.py         (687 lines)
├── chapter-04/
│   ├── README.md
│   └── system_prompts.py              (704 lines)
├── chapter-05/
│   ├── README.md
│   └── conversation_history.py        (573 lines)
├── chapter-06/
│   ├── README.md
│   └── rag_fundamentals.py            (873 lines)
├── chapter-07/
│   ├── README.md
│   └── advanced_retrieval.py          (744 lines)
├── chapter-08/
│   ├── README.md
│   ├── tool_use.py                    (614 lines)
│   └── codebase_mcp_server.py         (186 lines)
├── chapter-09/
│   ├── README.md
│   └── memory_persistence.py          (1,523 lines)
├── chapter-10/
│   ├── README.md
│   └── multi_agent.py                 (1,370 lines)
├── chapter-11/
│   ├── README.md
│   └── production_design.py           (1,507 lines)
├── chapter-12/
│   ├── README.md
│   └── testing_ai.py                  (818 lines)
├── chapter-13/
│   ├── README.md
│   └── debugging_observability.py     (1,581 lines)
└── chapter-14/
    ├── README.md
    └── security_safety.py             (1,427 lines)
```
