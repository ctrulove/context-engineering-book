"""
Chapter 6: Retrieval-Augmented Generation (RAG) — Code Examples
From "Context Engineering: Building Reliable AI Systems"

This module provides working implementations of:
- Python file chunking (AST-based)
- Recursive text splitting
- Embedding and vector search (via sentence-transformers + Chroma)
- Hybrid search with Reciprocal Rank Fusion (RRF)
- CodebaseRAG: full RAG pipeline for codebase search
- Debugging and evaluation utilities

Requirements:
    pip install chromadb sentence-transformers scikit-learn

Optional (for hybrid search):
    pip install rank-bm25

Usage:
    python rag_fundamentals.py
"""

import ast
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Tuple


# ---------------------------------------------------------------------------
# Section: Python File Chunking (AST-based)
# ---------------------------------------------------------------------------

def chunk_python_file(content: str, filename: str) -> list:
    """Chunk Python file by functions and classes using AST parsing.

    Preserves complete semantic units (functions, classes) instead of
    splitting at arbitrary character boundaries.

    Args:
        content: Python source code as a string
        filename: Source file path for metadata

    Returns:
        List of chunk dicts with 'content' and 'metadata' keys

    Example output:
        [
            {
                "content": "def calculate_discount(user, cart):\\n    ...",
                "metadata": {
                    "source": "payments.py",
                    "type": "FunctionDef",
                    "name": "calculate_discount",
                    "lines": "1-8"
                }
            }
        ]
    """
    chunks = []

    try:
        tree = ast.parse(content)
        lines = content.split('\n')

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                start = node.lineno - 1
                end = node.end_lineno
                chunk_content = '\n'.join(lines[start:end])

                # Skip tiny chunks (one-liners without docstrings)
                if len(chunk_content) < 50:
                    continue

                chunks.append({
                    "content": chunk_content,
                    "metadata": {
                        "source": filename,
                        "type": type(node).__name__,
                        "name": node.name,
                        "lines": f"{node.lineno}-{node.end_lineno}",
                    }
                })

    except SyntaxError:
        # Fall back to file-level chunk for non-parseable files
        chunks.append({
            "content": content[:2000],  # Truncate very long files
            "metadata": {
                "source": filename,
                "type": "file",
                "name": filename,
            }
        })

    return chunks


# ---------------------------------------------------------------------------
# Section: Chunking Quality Testing
# ---------------------------------------------------------------------------

def test_chunking_quality(chunks: list, test_queries: list):
    """Verify chunks contain expected information.

    Run this before building the full pipeline to catch chunking
    errors early — if expected content isn't in any chunk, retrieval
    will fail regardless of everything else.

    Args:
        chunks: List of chunk dicts from chunk_python_file()
        test_queries: List of (query_description, expected_content) tuples

    Example output:
        ✓ Query 'platinum discount' → Found in chunk from payments.py
        ✗ Query 'tax calculation' → Expected content not in any chunk!
    """
    hits = 0
    misses = 0

    for query, expected_content in test_queries:
        found = False
        for chunk in chunks:
            if expected_content.lower() in chunk["content"].lower():
                found = True
                print(f"✓ Query '{query}' → Found in chunk from {chunk['metadata']['source']}")
                hits += 1
                break

        if not found:
            print(f"✗ Query '{query}' → Expected content not in any chunk!")
            print(f"  Looking for: {expected_content[:100]}...")
            misses += 1

    print(f"\nChunking quality: {hits}/{hits + misses} queries have content in chunks")
    return {"hits": hits, "misses": misses}


# ---------------------------------------------------------------------------
# Section: Recursive Text Splitting
# ---------------------------------------------------------------------------

class RecursiveTextSplitter:
    """Split text on natural boundaries (paragraphs, sentences, words).

    Corresponds to Level 2 in Greg Kamradt's "Five Levels of Text Splitting."
    Good default for documentation and prose content.

    Args:
        chunk_size: Maximum characters per chunk
        chunk_overlap: Number of overlapping characters between consecutive chunks
        separators: Priority-ordered list of split boundaries
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50,
                 separators: Optional[List[str]] = None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def split_text(self, text: str) -> list:
        """Split text recursively, respecting natural boundaries.

        Example output:
            ['First paragraph content...', 'Second paragraph content...']
        """
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        # Find the best separator that produces splits within size limits
        chunks = self._split_recursive(text, 0)
        return [c.strip() for c in chunks if c.strip()]

    def _split_recursive(self, text: str, sep_index: int) -> list:
        """Recursively split on separators, merging small pieces."""
        if len(text) <= self.chunk_size or sep_index >= len(self.separators):
            return [text] if text.strip() else []

        separator = self.separators[sep_index]

        if not separator:  # Empty string = character-level split
            return [text[i:i + self.chunk_size]
                    for i in range(0, len(text), self.chunk_size - self.chunk_overlap)]

        splits = text.split(separator)
        splits = [s for s in splits if s.strip()]

        if not splits:
            return self._split_recursive(text, sep_index + 1)

        # Merge small consecutive splits into chunks
        merged = []
        current = ""

        for split in splits:
            candidate = current + separator + split if current else split

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    merged.append(current)
                # If single split exceeds chunk_size, recurse with next separator
                if len(split) > self.chunk_size:
                    merged.extend(self._split_recursive(split, sep_index + 1))
                    current = ""
                else:
                    current = split

        if current:
            merged.append(current)

        # Add overlap between chunks
        if self.chunk_overlap > 0 and len(merged) > 1:
            overlapped = [merged[0]]
            for i in range(1, len(merged)):
                prev = merged[i - 1]
                overlap = prev[-self.chunk_overlap:] if len(prev) > self.chunk_overlap else prev
                overlapped.append(overlap + separator + merged[i])
            return overlapped

        return merged


# ---------------------------------------------------------------------------
# Section: Reciprocal Rank Fusion (RRF)
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(
    ranked_lists: List[List[str]],
    k: int = 60
) -> List[Tuple[str, float]]:
    """Merge multiple ranked result lists using Reciprocal Rank Fusion.

    RRF was introduced by Cormack, Clarke, and Büttcher (SIGIR 2009).
    It converts incompatible scoring scales to pure ranks and rewards
    consensus — documents that appear in multiple lists rank higher.

    Formula: score(d) = Σ 1/(k + rank_i) for each ranker i

    Args:
        ranked_lists: List of ranked document ID lists (most relevant first)
        k: Smoothing constant (default 60). Lower values let top results
           dominate; higher values reward consensus more heavily.

    Returns:
        List of (doc_id, rrf_score) tuples sorted by descending score

    Example:
        >>> bm25_results = ["auth_errors.py", "middleware.py", "login.py"]
        >>> dense_results = ["error_handler.py", "auth_errors.py", "security.py"]
        >>> fused = reciprocal_rank_fusion([bm25_results, dense_results])
        >>> fused[0]
        ('auth_errors.py', 0.03252...)  # Wins via consensus
    """
    scores: Dict[str, float] = {}

    for ranked_list in ranked_lists:
        for rank, doc_id in enumerate(ranked_list):
            # rank is 0-indexed, but RRF uses 1-indexed ranks
            scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank + 1)

    # Sort by score descending
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_search_with_rrf(
    query: str,
    collection,
    bm25_index,
    top_k: int = 10,
    rrf_k: int = 60
) -> list:
    """Combine vector and keyword search using RRF.

    Runs dense (vector) and sparse (BM25) search in parallel,
    then merges results with Reciprocal Rank Fusion.

    Args:
        query: Search query string
        collection: Chroma collection for vector search
        bm25_index: BM25 index for keyword search
        top_k: Number of final results to return
        rrf_k: RRF smoothing constant

    Returns:
        List of document IDs ranked by fused relevance
    """
    # Dense search (semantic)
    dense_results = collection.query(
        query_texts=[query],
        n_results=top_k * 2  # Retrieve more, then merge
    )
    dense_ids = dense_results["ids"][0] if dense_results["ids"] else []

    # Sparse search (keyword) — uses rank-bm25 library
    sparse_scores = bm25_index.get_scores(query.split())
    sparse_ranked = sorted(
        range(len(sparse_scores)),
        key=lambda i: sparse_scores[i],
        reverse=True
    )[:top_k * 2]
    sparse_ids = [f"chunk_{i}" for i in sparse_ranked]

    # Fuse with RRF
    fused = reciprocal_rank_fusion([dense_ids, sparse_ids], k=rrf_k)

    return [doc_id for doc_id, score in fused[:top_k]]


# ---------------------------------------------------------------------------
# Section: CodebaseRAG — Full RAG Pipeline
# ---------------------------------------------------------------------------

class CodebaseRAG:
    """RAG-powered codebase search for CodebaseAI.

    Indexes Python files by extracting functions and classes via AST,
    embeds them with sentence-transformers, stores in Chroma, and
    retrieves relevant code for natural language queries.

    Example:
        rag = CodebaseRAG("./my-project")
        rag.index_codebase()
        results = rag.retrieve("how does authentication work")
        context = rag.format_context(results)
    """

    def __init__(self, codebase_path: str, model_name: str = 'all-MiniLM-L6-v2'):
        """Initialize CodebaseRAG.

        Args:
            codebase_path: Path to Python project root
            model_name: Sentence-transformer model for embeddings
        """
        self.codebase_path = Path(codebase_path)
        self.model_name = model_name
        self.indexed = False
        self._chunks = []  # Store chunks for debugging

        # Lazy imports — only fail if actually used without install
        try:
            from sentence_transformers import SentenceTransformer
            import chromadb
            self.embedding_model = SentenceTransformer(model_name)
            self.client = chromadb.Client()
            self.collection = self.client.create_collection(
                name="codebase",
                metadata={"embedding_model": model_name}
            )
        except ImportError as e:
            raise ImportError(
                f"Required packages not installed: {e}\n"
                "Install with: pip install chromadb sentence-transformers"
            )

    def index_codebase(self) -> dict:
        """Index all Python files in the codebase.

        Returns:
            Dict with 'chunks' count and 'files' count

        Example output:
            Indexed 47 chunks from ./my-project
            {'chunks': 47, 'files': 12}
        """
        self._chunks = []

        for py_file in self.codebase_path.rglob("*.py"):
            try:
                content = py_file.read_text()
                file_chunks = chunk_python_file(content, str(py_file))
                self._chunks.extend(file_chunks)
            except Exception as e:
                print(f"Warning: Could not process {py_file}: {e}")

        if not self._chunks:
            raise ValueError(
                f"No chunks created from {self.codebase_path}. "
                "Check that the path contains .py files."
            )

        # Add to vector database
        self.collection.add(
            documents=[c["content"] for c in self._chunks],
            metadatas=[c["metadata"] for c in self._chunks],
            ids=[f"chunk_{i}" for i in range(len(self._chunks))]
        )

        self.indexed = True
        file_count = len(set(
            c["metadata"]["source"] for c in self._chunks
        ))
        print(f"Indexed {len(self._chunks)} chunks from {self.codebase_path}")

        return {"chunks": len(self._chunks), "files": file_count}

    def retrieve(self, query: str, top_k: int = 5) -> list:
        """Retrieve relevant code chunks for a query.

        Args:
            query: Natural language question about the codebase
            top_k: Number of results to return

        Returns:
            List of dicts with 'content', 'source', 'type', 'name', 'rank'

        Example output:
            [
                {"content": "def auth_user(...)...", "source": "auth.py",
                 "type": "FunctionDef", "name": "auth_user", "rank": 1},
                ...
            ]
        """
        if not self.indexed:
            raise RuntimeError(
                "Codebase not indexed. Call index_codebase() first."
            )

        results = self.collection.query(
            query_texts=[query],
            n_results=top_k
        )

        retrieved = []
        for i, (doc, metadata) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0]
        )):
            retrieved.append({
                "content": doc,
                "source": metadata.get("source", "unknown"),
                "type": metadata.get("type", "unknown"),
                "name": metadata.get("name", "unknown"),
                "rank": i + 1
            })

        return retrieved

    def format_context(self, retrieved: list) -> str:
        """Format retrieved chunks for LLM context.

        Places most relevant chunks first, following the 'Lost in
        the Middle' research on position effects (Liu et al., 2024).
        """
        parts = ["=== Retrieved Code ===\n"]

        for chunk in retrieved:
            parts.append(
                f"--- {chunk['source']} "
                f"({chunk['type']}: {chunk['name']}) ---"
            )
            parts.append(chunk["content"])
            parts.append("")

        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Section: RAG Debugging Utilities
# ---------------------------------------------------------------------------

def verify_data_exists(collection, expected_content: str) -> bool:
    """Check if expected content exists in the vector database index.

    Args:
        collection: Chroma collection to search
        expected_content: String that should appear in at least one chunk

    Example output:
        ✓ Found: class RateLimiter...
    """
    all_docs = collection.get()

    for doc in all_docs["documents"]:
        if expected_content.lower() in doc.lower():
            print(f"✓ Found: {expected_content[:50]}...")
            return True

    print(f"✗ Not found: {expected_content[:50]}...")
    print("Check: Was this content chunked? Was the file indexed?")
    return False


def debug_retrieval(collection, query: str, expected_source: str):
    """Check if retrieval returns expected results.

    Runs a query and shows where (if at all) the expected source
    appears in the ranked results.

    Args:
        collection: Chroma collection to query
        query: Natural language search query
        expected_source: Filename expected in results

    Example output:
        Query: how does rate limiting work
        Looking for content from: rate_limiter.py
        → 1. rate_limiter.py
             ✓ Found expected content at rank 1
    """
    results = collection.query(query_texts=[query], n_results=10)

    print(f"Query: {query}")
    print(f"Looking for content from: {expected_source}")
    print("\nTop 10 results:")

    found_expected = False
    for i, (doc, metadata) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0]
    )):
        source = metadata.get("source", "unknown")
        is_expected = expected_source in source
        marker = "→" if is_expected else " "

        print(f"{marker} {i+1}. {source}")
        print(f"     Preview: {doc[:100]}...")

        if is_expected:
            found_expected = True
            print(f"     ✓ Found expected content at rank {i+1}")

    if not found_expected:
        print(f"\n✗ Expected source '{expected_source}' not in top 10")
        print("Possible causes:")
        print("  - Query doesn't match content semantically")
        print("  - Embedding model mismatch")
        print("  - Better matches are drowning out the expected result")


def debug_similarity(model, query: str, expected_content: str):
    """Check semantic similarity between query and expected content.

    Useful for diagnosing why retrieval misses specific content.
    Low similarity suggests semantic mismatch — consider hybrid search.

    Args:
        model: SentenceTransformer model instance
        query: Search query string
        expected_content: Content you expect to be retrieved

    Example output:
        Query: how does authentication work
        Content: def authenticate_user(username, password)...
        Similarity: 0.612
        ✓ Good similarity. Should retrieve if in index.
    """
    from sklearn.metrics.pairwise import cosine_similarity

    query_vec = model.encode([query])
    content_vec = model.encode([expected_content])

    similarity = cosine_similarity(query_vec, content_vec)[0][0]

    print(f"Query: {query}")
    print(f"Content: {expected_content[:100]}...")
    print(f"Similarity: {similarity:.3f}")

    if similarity < 0.3:
        print("⚠ Very low similarity. Consider:")
        print("  - Query expansion (add synonyms)")
        print("  - Hybrid search (add keyword matching)")
        print("  - Better chunking (add context to chunks)")
    elif similarity < 0.5:
        print("⚠ Moderate similarity. May need reranking to surface.")
    else:
        print("✓ Good similarity. Should retrieve if in index.")


def trace_rag_query(rag_system: CodebaseRAG, query: str) -> dict:
    """Full trace of RAG pipeline for a single query.

    Walks through retrieval → context formation → grounding check
    to help diagnose where failures occur.

    Args:
        rag_system: Initialized and indexed CodebaseRAG instance
        query: Natural language query to trace

    Example output:
        === RAG Trace: how does auth work ===
        1. RETRIEVAL
           - auth.py: authenticate_user
        2. CONTEXT
           Context length: 342 chars
        3. GROUNDING CHECK
           Sources retrieved: ['auth.py']
    """
    print(f"=== RAG Trace: {query} ===\n")

    # 1. Retrieval
    print("1. RETRIEVAL")
    retrieved = rag_system.retrieve(query, top_k=5)
    if not retrieved:
        print("   ✗ No results retrieved!")
        return {"retrieved": [], "context": "", "sources": []}

    for r in retrieved:
        print(f"   - {r['source']}: {r['name']} (rank {r['rank']})")

    # 2. Context formation
    print("\n2. CONTEXT")
    context = rag_system.format_context(retrieved)
    print(f"   Context length: {len(context)} chars")
    print(f"   Preview: {context[:200]}...")

    # 3. Grounding check
    print("\n3. GROUNDING CHECK")
    sources = [r["source"] for r in retrieved]
    names = [r["name"] for r in retrieved]
    print(f"   Sources retrieved: {sources}")
    print(f"   Functions/classes: {names}")

    return {
        "retrieved": retrieved,
        "context": context,
        "sources": sources,
    }


# ---------------------------------------------------------------------------
# Section: Retrieval Evaluation
# ---------------------------------------------------------------------------

def evaluate_retrieval(
    rag_system: CodebaseRAG,
    eval_dataset: List[Dict]
) -> dict:
    """Measure retrieval quality across an evaluation dataset.

    Args:
        rag_system: Initialized and indexed CodebaseRAG instance
        eval_dataset: List of dicts with 'question' and 'expected_source' keys

    Returns:
        Dict with 'hit_rate', 'avg_rank', 'hits', 'misses'

    Example output:
        Retrieval Results:
          Hit rate: 80.0% (8/10)
          Average rank of correct result: 1.5
          Misses: 2
    """
    hits = 0
    misses = 0
    ranks = []

    for example in eval_dataset:
        retrieved = rag_system.retrieve(example["question"], top_k=5)
        sources = [r["source"] for r in retrieved]

        found = False
        for i, source in enumerate(sources):
            if example["expected_source"] in source:
                hits += 1
                ranks.append(i + 1)
                found = True
                break

        if not found:
            misses += 1
            print(
                f"MISS: '{example['question']}' — "
                f"expected {example['expected_source']}"
            )
            print(f"  Got: {sources}")

    total = hits + misses
    hit_rate = hits / total if total > 0 else 0
    avg_rank = sum(ranks) / len(ranks) if ranks else 0

    print(f"\nRetrieval Results:")
    print(f"  Hit rate: {hit_rate:.1%} ({hits}/{total})")
    print(f"  Average rank of correct result: {avg_rank:.1f}")
    print(f"  Misses: {misses}")

    return {
        "hit_rate": hit_rate,
        "avg_rank": avg_rank,
        "hits": hits,
        "misses": misses,
    }


# ---------------------------------------------------------------------------
# Section: RAG Quality Logging
# ---------------------------------------------------------------------------

def log_rag_interaction(
    query: str,
    retrieved: list,
    answer: str,
    user_feedback: Optional[str] = None
) -> dict:
    """Log a RAG interaction for debugging and improvement.

    Args:
        query: User's original query
        retrieved: List of retrieved chunk dicts
        answer: Generated answer text
        user_feedback: Optional feedback ('positive', 'negative')

    Returns:
        Log entry dict (write to your logging system)
    """
    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "query": query,
        "retrieved_sources": [r.get("source", "unknown") for r in retrieved],
        "retrieved_names": [r.get("name", "unknown") for r in retrieved],
        "answer_preview": answer[:200],
        "user_feedback": user_feedback,
        "retrieval_count": len(retrieved),
    }

    # In production: logger.info(json.dumps(log_entry))
    return log_entry


# ---------------------------------------------------------------------------
# Section: Example Usage & Self-Test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Chapter 6: Retrieval-Augmented Generation (RAG) - Code Examples\n")
    print("=" * 60)

    # ── Example 1: AST-based Python Chunking ──
    print("\n1. AST-BASED PYTHON CHUNKING")
    print("-" * 40)

    sample_code = '''
def calculate_discount(user, cart):
    """Calculate discount based on user tier and cart value.

    Discount tiers:
    - Bronze: 5% off orders over $100
    - Silver: 10% off orders over $50
    - Gold: 15% off all orders
    - Platinum: 20% off all orders + free shipping
    """
    if user.tier == "platinum":
        cart.shipping = 0
        return cart.total * 0.20
    elif user.tier == "gold":
        return cart.total * 0.15
    elif user.tier == "silver" and cart.total > 50:
        return cart.total * 0.10
    elif user.tier == "bronze" and cart.total > 100:
        return cart.total * 0.05
    return 0

class PaymentProcessor:
    """Process payments for orders."""

    def __init__(self, gateway):
        self.gateway = gateway

    def process(self, amount, currency="USD"):
        """Process a payment through the gateway."""
        if amount <= 0:
            raise ValueError("Amount must be positive")
        return self.gateway.charge(amount, currency)

    def refund(self, transaction_id):
        """Refund a previous transaction."""
        return self.gateway.refund(transaction_id)
'''

    chunks = chunk_python_file(sample_code, "payments.py")
    print(f"Created {len(chunks)} chunks:")
    for chunk in chunks:
        meta = chunk["metadata"]
        lines = len(chunk["content"].split('\n'))
        print(f"  {meta['type']:15s} {meta['name']:25s} ({lines} lines)")

    # ── Example 2: Chunking Quality Testing ──
    print(f"\n\n2. CHUNKING QUALITY TEST")
    print("-" * 40)

    test_queries = [
        ("platinum discount", "cart.total * 0.20"),
        ("free shipping", "cart.shipping = 0"),
        ("payment processing", "gateway.charge"),
        ("refund logic", "gateway.refund"),
    ]
    test_chunking_quality(chunks, test_queries)

    # ── Example 3: Recursive Text Splitting ──
    print(f"\n\n3. RECURSIVE TEXT SPLITTING")
    print("-" * 40)

    long_text = (
        "RAG systems combine retrieval with generation. The retrieval stage "
        "finds relevant documents from a knowledge base. The generation stage "
        "synthesizes an answer from the retrieved context.\n\n"
        "Chunking is the most important decision in RAG pipeline design. "
        "Bad chunking leads to bad retrieval, which leads to bad answers. "
        "Good chunking preserves semantic coherence within each chunk.\n\n"
        "Hybrid search combines dense (vector) and sparse (keyword) retrieval. "
        "Reciprocal Rank Fusion merges the two ranked lists by rewarding "
        "documents that appear in both result sets."
    )

    splitter = RecursiveTextSplitter(chunk_size=200, chunk_overlap=30)
    text_chunks = splitter.split_text(long_text)
    print(f"Original: {len(long_text)} chars")
    print(f"Split into {len(text_chunks)} chunks:")
    for i, chunk in enumerate(text_chunks):
        print(f"  Chunk {i}: {len(chunk)} chars — \"{chunk[:60]}...\"")

    # ── Example 4: Reciprocal Rank Fusion ──
    print(f"\n\n4. RECIPROCAL RANK FUSION")
    print("-" * 40)

    # Simulate hybrid search results
    bm25_results = ["auth_errors.py", "middleware.py", "login.py"]
    dense_results = ["error_handler.py", "auth_errors.py", "security.py"]

    print("BM25 (keyword) results:")
    for i, doc in enumerate(bm25_results):
        print(f"  {i+1}. {doc}")

    print("Dense (vector) results:")
    for i, doc in enumerate(dense_results):
        print(f"  {i+1}. {doc}")

    fused = reciprocal_rank_fusion([bm25_results, dense_results], k=60)

    print("\nRRF-fused results (k=60):")
    for doc_id, score in fused:
        in_bm25 = "✓" if doc_id in bm25_results else "✗"
        in_dense = "✓" if doc_id in dense_results else "✗"
        print(f"  {doc_id:20s}  score={score:.5f}  BM25={in_bm25} Dense={in_dense}")

    # Show consensus winner
    winner = fused[0]
    print(f"\n→ Winner: {winner[0]} (appeared in both lists = consensus boost)")

    # ── Example 5: Embedding Similarity Comparison ──
    print(f"\n\n5. EMBEDDING SIMILARITY COMPARISON")
    print("-" * 40)

    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity

        model = SentenceTransformer('all-MiniLM-L6-v2')

        sentences = [
            "def authenticate_user(username, password):",
            "Verify user credentials and return a session token",
            "Calculate the total price including tax and shipping",
        ]

        vectors = model.encode(sentences)

        print("Comparing embeddings:")
        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):
                sim = cosine_similarity([vectors[i]], [vectors[j]])[0][0]
                print(f"  '{sentences[i][:45]}...'")
                print(f"  '{sentences[j][:45]}...'")
                print(f"  → Similarity: {sim:.3f}\n")

    except ImportError:
        print("  (Skipping — install sentence-transformers and scikit-learn)")

    print("\n" + "=" * 60)
    print("All RAG code examples executed successfully!")
