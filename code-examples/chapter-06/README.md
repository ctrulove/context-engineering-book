# Chapter 6: RAG Fundamentals

Code examples for building retrieval-augmented generation pipelines with chunking, embedding, and hybrid search.

## File

**`rag_fundamentals.py`** (873 lines)

## Dependencies

Optional (graceful fallback to mocks if not installed):

```bash
pip install sentence-transformers chromadb scikit-learn rank-bm25 anthropic
```

## Key Classes

| Class | Purpose |
|-------|---------|
| `RecursiveTextSplitter` | Hierarchical text chunking with configurable separators and overlap |
| `CodebaseRAG` | **CodebaseAI v0.5.0** — full RAG pipeline: chunk → embed → store → retrieve → generate |

## Key Functions

| Function | Purpose |
|----------|---------|
| `chunk_python_file()` | AST-based Python chunking that preserves function/class boundaries |
| `test_chunking_quality()` | Validates chunk quality (completeness, size, overlap) |
| `reciprocal_rank_fusion()` | Merges ranked lists using RRF formula (k=60) |
| `hybrid_search_with_rrf()` | Combines dense vector search with BM25 keyword search |
| `evaluate_retrieval()` | Measures hit rate and average rank on an evaluation dataset |
| `debug_retrieval()` | Diagnostic walkthrough for retrieval failures |
| `debug_similarity()` | Inspects embedding similarity scores for debugging |
| `trace_rag_query()` | Full pipeline trace: query → retrieval → generation |
| `log_rag_interaction()` | Logs RAG interactions for evaluation dataset building |

## Running

```bash
python rag_fundamentals.py
```

Runs 5 self-contained examples: chunking, RAG pipeline, hybrid search, evaluation, and debugging.

## Related Appendix

See [Appendix A: Tool and Framework Reference](../../chapters/appendices/appendix-a-tool-framework-reference.md) §A.2–A.3 for vector database and embedding model comparisons.

## CodebaseAI Version

**v0.5.0** — Adds RAG pipeline with AST-based chunking, Chroma vector store, and hybrid search.
