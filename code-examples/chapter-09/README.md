# Chapter 9: Memory and Persistence

Code examples for cross-session memory with SQLite persistence, scoring, contradiction detection, and privacy controls.

## File

**`memory_persistence.py`** (1,523 lines) — Standard library only (uses sqlite3)

## Key Classes

| Class | Purpose |
|-------|---------|
| `Memory` | Memory dataclass with content, topic, importance, timestamps, embeddings |
| `ScoringWeights` | Configurable weights for hybrid scoring (recency, relevance, importance) |
| `SimpleEmbedding` | Lightweight bag-of-words embeddings (no external dependencies) |
| `MemoryStore` | SQLite-backed memory store with hybrid retrieval scoring |
| `MemoryExtractor` | Extracts structured memories from conversation turns |
| `MemoryPruner` | Eviction strategies: LRU, relevance-based, combined |
| `PrivacyControls` | GDPR-aware controls: field masking, PII detection, redaction, data export |
| `CodebaseAI` | **CodebaseAI v0.8.0** — cross-session memory with SQLite persistence |

## Key Functions

| Function | Purpose |
|----------|---------|
| `cosine_similarity()` | Vector similarity for memory retrieval |
| `recency_score()` / `relevance_score()` / `importance_score()` | Individual scoring components |
| `hybrid_score()` | Weighted combination of recency + relevance + importance |
| `detect_contradictions()` | Finds semantically similar memories with opposing sentiment |
| `store_with_contradiction_resolution()` | Stores memories while resolving contradictions |
| `debug_retrieval()` | Diagnostic tool showing score breakdown for each retrieved memory |
| `diagnose_memory_health()` | Health check: stale memories, low diversity, missing topics |

## Running

```bash
python memory_persistence.py
```

Runs 12 self-contained examples covering persistence, scoring, extraction, pruning, contradiction detection, privacy controls, and diagnostics.

## CodebaseAI Version

**v0.8.0** — Adds cross-session memory with SQLite persistence, hybrid scoring, and privacy controls. Builds on Chapter 5's within-session conversation management.
