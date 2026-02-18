# Chapter 7: Advanced Retrieval and Compression

Code examples for reranking, query expansion, context compression, and retrieval evaluation.

## File

**`advanced_retrieval.py`** (744 lines)

## Dependencies

Optional (graceful fallback to mocks if not installed):

```bash
pip install sentence-transformers chromadb llmlingua anthropic
```

## Key Classes

| Class | Purpose |
|-------|---------|
| `RerankedRAG` | Adds cross-encoder reranking to base RAG pipeline |
| `CodebaseRAGv2` | **CodebaseAI v0.6.0** — hybrid retrieval with BM25, reranking, 4-config comparison |
| `RetrievalMetrics` | Tracks precision, recall, MRR, and latency for retrieval evaluation |

## Key Functions

| Function | Purpose |
|----------|---------|
| `evaluate_retrieval()` | Measures retrieval quality with hit rate and average rank |
| `test_reranker_domain_fit()` | Tests whether a reranker model fits your domain data |
| `expand_query()` | HyDE-style query expansion using LLM-generated hypothetical answers |
| `retrieve_with_expansion()` | Retrieval with automatic query expansion |
| `compress_context()` | Rule-based context compression (removes comments, blank lines) |
| `compress_with_llmlingua()` | LLM-based context compression using LLMLingua |
| `lazy_graph_retrieve()` | Simplified GraphRAG using entity co-occurrence |
| `isolate_regression()` | Binary search to find which retrieval change caused a regression |
| `find_regressions()` | Batch regression detection across an evaluation dataset |

## Running

```bash
python advanced_retrieval.py
```

Runs examples of reranking, query expansion, compression, and CodebaseRAGv2 comparison.

## CodebaseAI Version

**v0.6.0** — Adds hybrid retrieval (dense + BM25), cross-encoder reranking, and 4-configuration comparison.
