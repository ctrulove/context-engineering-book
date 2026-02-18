"""
Chapter 7: Advanced Retrieval and Compression
Code Examples

This module contains the complete, runnable implementations from Chapter 7.
"""

from dataclasses import dataclass
from typing import Optional
import time
import json

# -----------------------------------------------------------------------------
# Evaluation Framework
# -----------------------------------------------------------------------------

def evaluate_retrieval(rag_system, evaluation_set: list) -> dict:
    """
    Measure retrieval quality against known-good queries.

    Args:
        rag_system: RAG system with a retrieve() method
        evaluation_set: List of dicts with "query" and "expected_sources"

    Returns:
        Dict with precision, recall, and f1 scores

    Example:
        >>> eval_set = [
        ...     {"query": "authentication", "expected_sources": ["auth/login.py"]},
        ...     {"query": "discounts", "expected_sources": ["billing/discounts.py"]}
        ... ]
        >>> metrics = evaluate_retrieval(rag_system, eval_set)
        >>> print(f"Precision: {metrics['precision']:.2f}")
        Precision: 0.72
    """
    precision_scores = []
    recall_scores = []

    for test_case in evaluation_set:
        query = test_case["query"]
        expected_sources = set(test_case["expected_sources"])

        # Get what the system actually retrieves
        retrieved = rag_system.retrieve(query, top_k=5)
        retrieved_sources = set(r["source"] for r in retrieved)

        # Calculate precision: relevant / retrieved
        relevant_retrieved = retrieved_sources & expected_sources
        precision = len(relevant_retrieved) / len(retrieved_sources) if retrieved_sources else 0
        precision_scores.append(precision)

        # Calculate recall: relevant_retrieved / total_relevant
        recall = len(relevant_retrieved) / len(expected_sources) if expected_sources else 0
        recall_scores.append(recall)

    avg_precision = sum(precision_scores) / len(precision_scores)
    avg_recall = sum(recall_scores) / len(recall_scores)

    return {
        "precision": avg_precision,
        "recall": avg_recall,
        "f1": 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall)
              if (avg_precision + avg_recall) > 0 else 0
    }


# -----------------------------------------------------------------------------
# Reranking
# -----------------------------------------------------------------------------

class RerankedRAG:
    """
    RAG system with cross-encoder reranking.

    The cross-encoder processes query and document together, enabling
    finer-grained relevance scoring than embedding similarity alone.

    Example:
        >>> base_rag = CodebaseRAG("./my-project")
        >>> reranked = RerankedRAG(base_rag)
        >>> results = reranked.retrieve("authentication flow", top_k=5)
    """

    def __init__(self, base_rag, reranker_model: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'):
        """
        Initialize with a base RAG system and optional reranker model.

        Args:
            base_rag: Base RAG system with retrieve() method
            reranker_model: HuggingFace model ID for cross-encoder
        """
        from sentence_transformers import CrossEncoder

        self.base_rag = base_rag
        self.reranker = CrossEncoder(reranker_model)

    def retrieve(self, query: str, top_k: int = 5, candidates: int = 20) -> list:
        """
        Retrieve with reranking.

        Args:
            query: Search query
            top_k: Number of results to return
            candidates: Number of candidates to retrieve before reranking

        Returns:
            List of chunk dicts, reordered by relevance
        """
        # Step 1: Get more candidates than we need
        candidates_list = self.base_rag.retrieve(query, top_k=candidates)

        if not candidates_list:
            return []

        # Step 2: Score each candidate with cross-encoder
        pairs = [(query, c["content"]) for c in candidates_list]
        scores = self.reranker.predict(pairs)

        # Step 3: Sort by reranker score
        scored = list(zip(candidates_list, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        # Step 4: Return top_k after reranking
        return [item[0] for item in scored[:top_k]]


def test_reranker_domain_fit(reranker, domain_pairs: list) -> list:
    """
    Check if reranker scores align with domain-specific relevance.

    Use this to detect domain mismatch before deploying a reranker.

    Args:
        reranker: CrossEncoder instance
        domain_pairs: List of (query, relevant_doc, irrelevant_doc) tuples

    Returns:
        List of queries where reranker scored incorrectly

    Example:
        >>> mismatches = test_reranker_domain_fit(reranker, [
        ...     ("auth implementation", "def verify_jwt_token():", "def format_email():"),
        ... ])
    """
    mismatches = []

    for query, relevant_doc, irrelevant_doc in domain_pairs:
        relevant_score = reranker.predict([(query, relevant_doc)])[0]
        irrelevant_score = reranker.predict([(query, irrelevant_doc)])[0]

        if irrelevant_score > relevant_score:
            mismatches.append({
                "query": query,
                "relevant_score": float(relevant_score),
                "irrelevant_score": float(irrelevant_score),
            })

    return mismatches


# -----------------------------------------------------------------------------
# Query Expansion
# -----------------------------------------------------------------------------

def expand_query(llm_client, original_query: str, num_variants: int = 3) -> list:
    """
    Generate query variants for broader retrieval coverage.

    Args:
        llm_client: Anthropic client instance
        original_query: The user's original query
        num_variants: Number of variants to generate

    Returns:
        List of queries (original + variants)

    Example:
        >>> variants = expand_query(client, "How does authentication work?")
        >>> print(variants)
        ['How does authentication work?', 'What is the login flow?',
         'How are user credentials verified?', 'Where is session management?']
    """
    prompt = f"""Generate {num_variants} alternative ways to ask this question.
Each variant should:
- Preserve the core intent
- Use different terminology
- Focus on different aspects that might be relevant

Original question: {original_query}

Return only the alternative questions, one per line."""

    response = llm_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}]
    )

    variants = response.content[0].text.strip().split('\n')
    return [original_query] + [v.strip() for v in variants if v.strip()]


def retrieve_with_expansion(rag_system, llm_client, query: str, top_k: int = 5) -> list:
    """
    Retrieve using query expansion for broader coverage.

    Generates query variants, retrieves for each, then merges results
    by how many variants retrieved each chunk.

    Args:
        rag_system: RAG system with retrieve() method
        llm_client: Anthropic client for query expansion
        query: User's original query
        top_k: Number of results to return

    Returns:
        List of chunk dicts, ranked by retrieval frequency
    """
    # Generate variants
    variants = expand_query(llm_client, query, num_variants=3)

    # Retrieve for each variant
    all_results = {}
    for variant in variants:
        results = rag_system.retrieve(variant, top_k=top_k)
        for r in results:
            doc_id = r["source"] + ":" + r.get("name", "unknown")
            if doc_id not in all_results:
                all_results[doc_id] = {"chunk": r, "hits": 0}
            all_results[doc_id]["hits"] += 1

    # Rank by number of query variants that retrieved this chunk
    sorted_results = sorted(
        all_results.values(),
        key=lambda x: x["hits"],
        reverse=True
    )

    return [r["chunk"] for r in sorted_results[:top_k]]


# -----------------------------------------------------------------------------
# Context Compression
# -----------------------------------------------------------------------------

def compress_context(llm_client, query: str, chunks: list, target_tokens: int = 1000) -> str:
    """
    Compress retrieved chunks to most relevant content.

    Uses an LLM to extract only the sentences and code that directly
    help answer the question.

    Args:
        llm_client: Anthropic client instance
        query: The user's question
        chunks: List of retrieved chunk dicts with "content" key
        target_tokens: Approximate target length

    Returns:
        Compressed context string

    Example:
        >>> compressed = compress_context(client, "How does auth work?", chunks)
        >>> print(f"Compressed from {sum(len(c['content']) for c in chunks)} to {len(compressed)} chars")
    """
    combined = "\n\n---\n\n".join([c["content"] for c in chunks])

    prompt = f"""Extract the most relevant information for answering this question.
Keep only sentences and code that directly help answer the question.
Remove boilerplate, imports, and unrelated logic.
Target length: approximately {target_tokens} tokens.

Question: {query}

Content to compress:
{combined}

Extracted relevant content:"""

    response = llm_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=target_tokens + 200,
        messages=[{"role": "user", "content": prompt}]
    )

    return response.content[0].text


def compress_with_llmlingua(context: str, compression_ratio: float = 0.5) -> str:
    """
    Compress context using LLMLingua token-level compression.

    LLMLingua removes tokens that contribute little to meaning,
    achieving higher compression ratios than extractive methods.

    Args:
        context: Text to compress
        compression_ratio: Target ratio (0.5 = keep 50% of tokens)

    Returns:
        Compressed text

    Note:
        Requires: pip install llmlingua
    """
    from llmlingua import PromptCompressor

    compressor = PromptCompressor(
        model_name="microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
        use_llmlingua2=True
    )

    result = compressor.compress_prompt(
        context,
        rate=compression_ratio,
        force_tokens=["def", "class", "return", "if", "else"],  # Preserve code structure
    )

    return result["compressed_prompt"]


# -----------------------------------------------------------------------------
# Lazy GraphRAG
# -----------------------------------------------------------------------------

def lazy_graph_retrieve(llm_client, rag_system, query: str, top_k: int = 10) -> list:
    """
    Graph-style retrieval without pre-built knowledge graph.

    Extracts entities from initial retrieval, then retrieves chunks
    related to those entities for relationship-aware results.

    Args:
        llm_client: Anthropic client for entity extraction
        rag_system: RAG system with retrieve() method
        query: User's query
        top_k: Number of final results to return

    Returns:
        List of chunk dicts including entity-related content
    """
    # Step 1: Initial retrieval
    initial_chunks = rag_system.retrieve(query, top_k=5)

    # Step 2: Extract entities from retrieved chunks
    content_preview = "\n".join([c['content'][:500] for c in initial_chunks])
    entities_prompt = f"""List the key entities (people, systems, components, files) mentioned in this content:

{content_preview}

Return as a comma-separated list."""

    entities_response = llm_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=200,
        messages=[{"role": "user", "content": entities_prompt}]
    )

    entities = [e.strip() for e in entities_response.content[0].text.split(',')]

    # Step 3: Retrieve chunks related to extracted entities
    related_chunks = []
    for entity in entities[:3]:  # Limit to avoid explosion
        entity_results = rag_system.retrieve(entity, top_k=3)
        related_chunks.extend(entity_results)

    # Step 4: Deduplicate and return
    seen = set()
    unique_chunks = []
    for chunk in initial_chunks + related_chunks:
        chunk_id = chunk["source"] + ":" + chunk.get("name", "")
        if chunk_id not in seen:
            seen.add(chunk_id)
            unique_chunks.append(chunk)

    return unique_chunks[:top_k]


# -----------------------------------------------------------------------------
# CodebaseAI v0.6.0 - Full Implementation
# -----------------------------------------------------------------------------

@dataclass
class RetrievalMetrics:
    """Metrics for a single retrieval operation."""
    query: str
    candidates_retrieved: int
    reranked: bool
    latency_ms: float
    top_scores: list


class CodebaseRAGv2:
    """
    CodebaseAI RAG with reranking and evaluation.

    Evolution from Chapter 6:
    - Added cross-encoder reranking
    - Added retrieval metrics logging
    - Added evaluation framework

    Example:
        >>> rag = CodebaseRAGv2("./my-project", enable_reranking=True)
        >>> rag.index()
        >>> results, metrics = rag.retrieve("authentication flow")
        >>> print(f"Retrieved {len(results)} chunks in {metrics.latency_ms:.0f}ms")
    """

    VERSION = "0.6.0"

    def __init__(self, codebase_path: str, enable_reranking: bool = True):
        """
        Initialize RAG system with optional reranking.

        Args:
            codebase_path: Path to codebase to index
            enable_reranking: Whether to use cross-encoder reranking
        """
        # Import here to avoid circular dependency with chapter 6 code
        # In practice, this would import from the codebase_ai package
        from pathlib import Path

        self.codebase_path = Path(codebase_path)
        self.enable_reranking = enable_reranking
        self._indexed = False

        # Initialize embedding model
        from sentence_transformers import SentenceTransformer
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

        # Initialize vector store
        import chromadb
        self.client = chromadb.Client()
        self.collection = self.client.create_collection(
            name="codebase_v2",
            metadata={"embedding_model": "all-MiniLM-L6-v2", "version": self.VERSION}
        )

        # Reranking
        if enable_reranking:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        else:
            self.reranker = None

        # Metrics collection
        self.metrics_log = []

    def index(self) -> dict:
        """
        Index the codebase.

        Returns:
            Dict with indexing statistics
        """
        import ast

        chunks = []

        for py_file in self.codebase_path.rglob("*.py"):
            try:
                content = py_file.read_text()
                file_chunks = self._chunk_python_file(content, str(py_file))
                chunks.extend(file_chunks)
            except Exception as e:
                print(f"Warning: Could not process {py_file}: {e}")

        if not chunks:
            raise ValueError("No chunks created. Check your codebase path.")

        # Add to vector database
        self.collection.add(
            documents=[c["content"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
            ids=[f"chunk_{i}" for i in range(len(chunks))]
        )

        self._indexed = True
        return {"chunks": len(chunks), "files": len(list(self.codebase_path.rglob("*.py")))}

    def _chunk_python_file(self, content: str, filename: str) -> list:
        """Extract functions and classes as chunks."""
        import ast

        chunks = []

        try:
            tree = ast.parse(content)
            lines = content.split('\n')

            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    start = node.lineno - 1
                    end = node.end_lineno
                    chunk_content = '\n'.join(lines[start:end])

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
            chunks.append({
                "content": content[:2000],
                "metadata": {
                    "source": filename,
                    "type": "file",
                    "name": filename,
                }
            })

        return chunks

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidates: int = 20,
        log_metrics: bool = True
    ) -> tuple[list, Optional[RetrievalMetrics]]:
        """
        Retrieve with optional reranking.

        Args:
            query: Search query
            top_k: Number of results to return
            candidates: Number of candidates before reranking
            log_metrics: Whether to log metrics

        Returns:
            Tuple of (retrieved_chunks, metrics)
        """
        if not self._indexed:
            raise RuntimeError("Codebase not indexed. Call index() first.")

        start = time.time()

        # Step 1: Get candidates from vector search
        results = self.collection.query(
            query_texts=[query],
            n_results=candidates
        )

        candidate_chunks = []
        for doc, metadata in zip(results["documents"][0], results["metadatas"][0]):
            candidate_chunks.append({
                "content": doc,
                "source": metadata["source"],
                "type": metadata["type"],
                "name": metadata["name"],
            })

        # Step 2: Rerank if enabled
        if self.enable_reranking and self.reranker and len(candidate_chunks) > 0:
            pairs = [(query, c["content"]) for c in candidate_chunks]
            scores = self.reranker.predict(pairs)

            scored = list(zip(candidate_chunks, scores))
            scored.sort(key=lambda x: x[1], reverse=True)

            final_results = [item[0] for item in scored[:top_k]]
            top_scores = [float(item[1]) for item in scored[:top_k]]
        else:
            final_results = candidate_chunks[:top_k]
            top_scores = []

        latency = (time.time() - start) * 1000

        metrics = RetrievalMetrics(
            query=query,
            candidates_retrieved=len(candidate_chunks),
            reranked=self.enable_reranking,
            latency_ms=latency,
            top_scores=top_scores
        )

        if log_metrics:
            self.metrics_log.append(metrics)

        return final_results, metrics

    def evaluate(self, test_set: list) -> dict:
        """
        Evaluate retrieval quality against a test set.

        Args:
            test_set: List of {"query": str, "expected_sources": list}

        Returns:
            Dict with precision, recall, f1, and latency stats
        """
        precision_scores = []
        recall_scores = []
        latencies = []

        for test_case in test_set:
            query = test_case["query"]
            expected = set(test_case["expected_sources"])

            results, metrics = self.retrieve(query, top_k=5, log_metrics=False)
            retrieved = set(r["source"] for r in results)

            relevant = retrieved & expected
            precision = len(relevant) / len(retrieved) if retrieved else 0
            recall = len(relevant) / len(expected) if expected else 0

            precision_scores.append(precision)
            recall_scores.append(recall)
            latencies.append(metrics.latency_ms)

        avg_precision = sum(precision_scores) / len(precision_scores)
        avg_recall = sum(recall_scores) / len(recall_scores)

        return {
            "precision": avg_precision,
            "recall": avg_recall,
            "f1": 2 * avg_precision * avg_recall / (avg_precision + avg_recall)
                  if (avg_precision + avg_recall) > 0 else 0,
            "avg_latency_ms": sum(latencies) / len(latencies),
            "p95_latency_ms": sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0
        }

    def compare_configurations(self, test_set: list) -> dict:
        """
        Compare reranking vs. no reranking performance.

        Args:
            test_set: Evaluation test set

        Returns:
            Dict comparing both configurations
        """
        original_setting = self.enable_reranking

        # Evaluate with reranking
        self.enable_reranking = True
        with_reranking = self.evaluate(test_set)

        # Evaluate without reranking
        self.enable_reranking = False
        without_reranking = self.evaluate(test_set)

        # Restore setting
        self.enable_reranking = original_setting

        return {
            "with_reranking": with_reranking,
            "without_reranking": without_reranking,
            "precision_improvement": with_reranking["precision"] - without_reranking["precision"],
            "latency_cost_ms": with_reranking["avg_latency_ms"] - without_reranking["avg_latency_ms"]
        }


# -----------------------------------------------------------------------------
# Debugging Utilities
# -----------------------------------------------------------------------------

def isolate_regression(rag_system, test_set: list, components: list) -> dict:
    """
    Test each enhancement component's impact independently.

    Args:
        rag_system: RAG system with enable/disable methods
        test_set: Evaluation test set
        components: List of component names to test

    Returns:
        Dict mapping component names to their evaluation results
    """
    results = {}

    # Baseline: all components off
    rag_system.disable_all_enhancements()
    results["baseline"] = evaluate_retrieval(rag_system, test_set)

    # Test each component alone
    for component in components:
        rag_system.disable_all_enhancements()
        rag_system.enable(component)
        results[component] = evaluate_retrieval(rag_system, test_set)

    return results


def find_regressions(rag_system, test_set: list) -> list:
    """
    Find specific queries that got worse with enhancements.

    Args:
        rag_system: RAG system with enhancement toggle
        test_set: Evaluation test set

    Returns:
        List of regression details for each affected query
    """
    regressions = []

    for test_case in test_set:
        query = test_case["query"]
        expected = set(test_case["expected_sources"])

        # Without enhancement
        rag_system.enable_reranking = False
        baseline_results, _ = rag_system.retrieve(query, top_k=5, log_metrics=False)
        baseline_found = len(set(r["source"] for r in baseline_results) & expected)

        # With enhancement
        rag_system.enable_reranking = True
        enhanced_results, _ = rag_system.retrieve(query, top_k=5, log_metrics=False)
        enhanced_found = len(set(r["source"] for r in enhanced_results) & expected)

        if enhanced_found < baseline_found:
            regressions.append({
                "query": query,
                "baseline_found": baseline_found,
                "enhanced_found": enhanced_found,
                "expected": list(expected),
                "baseline_got": [r["source"] for r in baseline_results],
                "enhanced_got": [r["source"] for r in enhanced_results]
            })

    return regressions


if __name__ == "__main__":
    # Example usage
    print("Chapter 7: Advanced Retrieval and Compression")
    print("=" * 50)
    print("\nThis module provides:")
    print("- evaluate_retrieval(): Measure precision/recall against test set")
    print("- RerankedRAG: RAG with cross-encoder reranking")
    print("- expand_query(): Generate query variants")
    print("- compress_context(): LLM-based context compression")
    print("- lazy_graph_retrieve(): Graph-style retrieval without pre-built graph")
    print("- CodebaseRAGv2: Full implementation with evaluation")
    print("\nSee docstrings for usage examples.")
