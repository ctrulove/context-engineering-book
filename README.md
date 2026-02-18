# Context Engineering: From Vibe Coder to Software Engineer

**The practical guide to building production-ready AI applications.**

Context engineering is the art and science of designing what information your AI sees. It's the difference between a demo that impresses and a system that works. This repository contains all code examples and the CodebaseAI learning project from the book.

## What's Inside

### [Code Examples](./code-examples/) (Chapters 1-14)

Standalone Python files for each chapter. Each extracts the chapter's key patterns into runnable code with proper imports, docstrings, and section comments.

| Chapter | File | Key Patterns |
|---------|------|-------------|
| 1. What Is Context Engineering? | [`context_basics.py`](./code-examples/chapter-01/context_basics.py) | ContextComponent, AttentionBudget, SimpleCodebaseAI |
| 2. The Context Window | [`context_window.py`](./code-examples/chapter-02/context_window.py) | ContextAnalyzer, LostInTheMiddle, ContextRot |
| 3. The Engineering Mindset | [`engineering_mindset.py`](./code-examples/chapter-03/engineering_mindset.py) | PromptVersionControl, SystematicDebugging |
| 4. System Prompts That Actually Work | [`system_prompts.py`](./code-examples/chapter-04/system_prompts.py) | FourComponents, DynamicVsStaticComponents |
| 5. Managing Conversation History | [`conversation_history.py`](./code-examples/chapter-05/conversation_history.py) | SlidingWindowMemory, TieredMemory |
| 6. RAG Fundamentals | [`rag_fundamentals.py`](./code-examples/chapter-06/rag_fundamentals.py) | CodebaseRAG, hybrid search (RRF) |
| 7. Advanced Retrieval | [`advanced_retrieval.py`](./code-examples/chapter-07/advanced_retrieval.py) | RerankedRAG, query expansion, compression |
| 8. Tool Use and Function Calling | [`tool_use.py`](./code-examples/chapter-08/tool_use.py) | DynamicToolRegistry, MCP server |
| 9. Memory and Persistence | [`memory_persistence.py`](./code-examples/chapter-09/memory_persistence.py) | MemoryStore, MemoryPruner, SQLite |
| 10. Multi-Agent Systems | [`multi_agent.py`](./code-examples/chapter-10/multi_agent.py) | Orchestrator, CircuitBreaker |
| 11. Designing for Production | [`production_design.py`](./code-examples/chapter-11/production_design.py) | ContextCache, ModelFallbackChain |
| 12. Testing AI Systems | [`testing_ai.py`](./code-examples/chapter-12/testing_ai.py) | EvaluationPipeline, LLMJudge |
| 13. Debugging and Observability | [`debugging_observability.py`](./code-examples/chapter-13/debugging_observability.py) | DistributedTracer, AlertManager |
| 14. Security and Safety | [`security_safety.py`](./code-examples/chapter-14/security_safety.py) | InputValidator, ActionGate |

**13,500+ lines of working code across 15 files.**

### [CodebaseAI Project](./codebase-ai/)

The running example that evolves throughout the book. Starts as a simple "paste code and ask questions" tool. Ends as a production-ready system with RAG, tool use, memory, multi-agent orchestration, and observability.

```bash
cd codebase-ai
pip install -r requirements.txt
cp .env.example .env  # Add your ANTHROPIC_API_KEY
python examples/ch01_simple_query.py
```

See the [CodebaseAI README](./codebase-ai/README.md) for full setup and usage.

## Quick Start

Most code examples use the standard library only:

```bash
# Clone the repo
git clone https://github.com/ctrulove/context-engineering-book.git
cd context-engineering-book

# Run any chapter (chapters 1-5, 9-14 need no dependencies)
python code-examples/chapter-01/context_basics.py
python code-examples/chapter-05/conversation_history.py
python code-examples/chapter-11/production_design.py
```

For chapters with optional external dependencies (6, 7, 8):

```bash
pip install -r code-examples/requirements.txt
python code-examples/chapter-06/rag_fundamentals.py
```

All optional dependencies are wrapped in `try/except` blocks -- files run without them using mock implementations.

## Dependencies

| Chapters | Requirements |
|----------|-------------|
| 1-5, 9-14 | Python 3.11+ (standard library only) |
| 6-8 | Optional: `sentence-transformers`, `chromadb`, `anthropic`, `mcp` |
| CodebaseAI | `anthropic`, `python-dotenv` |

## Read the Book

- **Free web version:** *Coming soon*
- **PDF download:** *Coming soon*
- **Website:** [augmentedadvisors.com](https://augmentedadvisors.com)

## About the Author

**Craig Trulove** is the founder of [Augmented Advisors](https://augmentedadvisors.com), an applied AI consultancy. With 18+ years of enterprise consulting experience and deep expertise in context engineering, he helps organizations build AI systems that actually work in production.

## License

MIT License -- see [LICENSE](./LICENSE) for details.
