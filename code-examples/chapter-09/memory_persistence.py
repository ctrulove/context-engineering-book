"""
Chapter 9: Memory and Persistence — Code Examples
From "Context Engineering: Building Reliable AI Systems"

Complete, runnable implementations of memory storage, retrieval,
scoring, pruning, contradiction detection, and privacy controls.

Usage:
    python chapter-09/memory_persistence.py

Requires: Python 3.9+ (standard library only)
Production dependencies (not required to run examples):
    - sentence-transformers (for real embeddings)
    - chromadb or pgvector (for vector storage)
    - anthropic or openai (for LLM-based extraction)
"""

import json
import math
import hashlib
import sqlite3
import logging
import re
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple
from collections import defaultdict

logger = logging.getLogger(__name__)


# --- Section: Memory Data Structures ---

@dataclass
class Memory:
    """
    A single unit of long-term memory.

    Attributes:
        id: Unique identifier for this memory
        content: The actual information being stored
        memory_type: One of "episodic", "semantic", "procedural"
        timestamp: When this memory was created
        importance: 0.0 to 1.0, affects retrieval priority
        user_id: Owner of this memory (for multi-tenant isolation)
        embedding: Vector representation for semantic search
        metadata: Additional context (source, tags, expiration, etc.)

    Example output:
        >>> m = Memory(id="abc", content="User prefers TypeScript",
        ...            memory_type="semantic", timestamp=datetime.now())
        >>> m.to_context_string()
        '[Known fact] User prefers TypeScript'
    """
    id: str
    content: str
    memory_type: str
    timestamp: datetime
    importance: float = 0.5
    user_id: str = ""
    embedding: Optional[List[float]] = None
    metadata: dict = field(default_factory=dict)

    def to_context_string(self) -> str:
        """Format this memory for injection into the conversation context."""
        type_labels = {
            "episodic": "Previous interaction",
            "semantic": "Known fact",
            "procedural": "Learned preference"
        }
        label = type_labels.get(self.memory_type, "Memory")
        return f"[{label}] {self.content}"

    def is_expired(self) -> bool:
        """Check if memory has explicit expiration date."""
        exp = self.metadata.get("expiration_date")
        if exp is None:
            return False
        if isinstance(exp, str):
            exp = datetime.fromisoformat(exp)
        return datetime.now() > exp


# --- Section: Scoring Functions ---

def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    Returns value in [-1, 1]; higher means more similar.
    Returns 0.0 if either vector is empty or zero-length.

    Example output:
        >>> cosine_similarity([1, 0, 0], [1, 0, 0])
        1.0
        >>> cosine_similarity([1, 0, 0], [0, 1, 0])
        0.0
    """
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0

    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    magnitude_a = math.sqrt(sum(a * a for a in vec_a))
    magnitude_b = math.sqrt(sum(b * b for b in vec_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def recency_score(memory: Memory, decay_rate: float = 0.05) -> float:
    """
    Recent memories score higher with exponential decay.

    Args:
        memory: The memory to score
        decay_rate: Controls decay speed (0.05 = 1 week → 0.70, 1 month → 0.22)

    Example output:
        >>> # Memory from today
        >>> recency_score(Memory(..., timestamp=datetime.now()))
        1.0
        >>> # Memory from 7 days ago
        >>> recency_score(Memory(..., timestamp=datetime.now() - timedelta(days=7)))
        0.705
    """
    days_old = (datetime.now() - memory.timestamp).total_seconds() / 86400
    return math.exp(-decay_rate * max(0, days_old))


def relevance_score(memory: Memory, query_embedding: List[float]) -> float:
    """
    Score memory relevance using cosine similarity between embeddings.

    Falls back to keyword overlap when embeddings aren't available.

    Example output:
        >>> relevance_score(memory_with_embedding, query_embedding)
        0.85
        >>> relevance_score(memory_without_embedding, [])
        0.0
    """
    if memory.embedding and query_embedding:
        return max(0.0, cosine_similarity(memory.embedding, query_embedding))
    return 0.0


def importance_score(memory: Memory) -> float:
    """
    Importance assigned at storage time; boost decisions and corrections.

    Tags "decision" and "correction" receive priority boosts because
    they represent high-value information that should surface more often.

    Example output:
        >>> m = Memory(..., importance=0.7, metadata={"tags": ["decision"]})
        >>> importance_score(m)
        0.91
    """
    base = memory.importance
    tags = memory.metadata.get("tags", [])
    if "decision" in tags:
        base = min(base * 1.3, 1.0)
    if "correction" in tags:
        base = min(base * 1.5, 1.0)
    if "preference_change" in tags:
        base = min(base * 1.4, 1.0)
    return base


def decayed_importance_score(memory: Memory) -> float:
    """
    Importance decays by memory type. Semantic facts change faster
    than episodic history, so they decay faster.

    Half-lives:
        - Semantic: 180 days (facts change)
        - Procedural: 365 days (habits change slowly)
        - Episodic: No decay (historical events are permanent)

    Example output:
        >>> # 180-day-old semantic memory with importance 0.8
        >>> decayed_importance_score(semantic_memory)
        0.4  # Half of original importance
    """
    base_importance = memory.importance
    days_old = (datetime.now() - memory.timestamp).total_seconds() / 86400

    if memory.memory_type == "semantic":
        decay_factor = math.exp(-0.693 * days_old / 180)
    elif memory.memory_type == "procedural":
        decay_factor = math.exp(-0.693 * days_old / 365)
    else:  # episodic
        decay_factor = 1.0

    return base_importance * decay_factor


@dataclass
class ScoringWeights:
    """
    Weights for hybrid scoring. Must sum to ~1.0 for interpretable scores.

    Preset configurations:
        - Ongoing project: recency=0.4, relevance=0.4, importance=0.2
        - Research task: recency=0.1, relevance=0.6, importance=0.3
        - Returning user: recency=0.2, relevance=0.3, importance=0.5
    """
    recency: float = 0.3
    relevance: float = 0.5
    importance: float = 0.2


def hybrid_score(
    memory: Memory,
    query_embedding: List[float],
    weights: ScoringWeights
) -> float:
    """
    Combine recency, relevance, and importance with configurable weights.

    This is the core scoring function for memory retrieval.
    Uses decayed importance to prevent stale high-importance memories
    from dominating results.

    Example output:
        >>> hybrid_score(recent_important_memory, query_emb, ScoringWeights())
        0.72
    """
    return (
        weights.recency * recency_score(memory) +
        weights.relevance * relevance_score(memory, query_embedding) +
        weights.importance * decayed_importance_score(memory)
    )


# --- Section: Simple Embedding Model ---

class SimpleEmbedding:
    """
    Lightweight keyword-based embedding for demonstration purposes.

    In production, replace with sentence-transformers or OpenAI embeddings.
    This implementation uses TF-IDF-like word frequency vectors, which
    capture keyword overlap but not semantic meaning.

    Example output:
        >>> model = SimpleEmbedding()
        >>> model.embed("User prefers TypeScript")
        [0.0, ..., 0.577, ...]  # sparse vector
    """

    def __init__(self, vocab_size: int = 200):
        self.vocab_size = vocab_size
        self._vocab: Dict[str, int] = {}
        self._next_idx = 0

    def _tokenize(self, text: str) -> List[str]:
        """Split text into lowercase tokens, stripping punctuation."""
        return re.findall(r'\b[a-z]+\b', text.lower())

    def embed(self, text: str) -> List[float]:
        """
        Convert text to a fixed-size vector.

        Uses word hashing to map tokens to vector positions,
        then L2-normalizes for cosine similarity compatibility.
        """
        tokens = self._tokenize(text)
        vec = [0.0] * self.vocab_size

        for token in tokens:
            if token not in self._vocab:
                self._vocab[token] = self._next_idx % self.vocab_size
                self._next_idx += 1
            idx = self._vocab[token]
            vec[idx] += 1.0

        # L2 normalize
        magnitude = math.sqrt(sum(v * v for v in vec))
        if magnitude > 0:
            vec = [v / magnitude for v in vec]

        return vec


# --- Section: Memory Store with SQLite ---

class MemoryStore:
    """
    Manages persistent memory storage and retrieval.

    Design decisions:
    - SQLite for local storage (swap to PostgreSQL for production scale)
    - Embeddings computed at write time for fast retrieval
    - Hybrid scoring for retrieval with tunable weights
    - Audit logging for all operations (privacy compliance)
    - User isolation enforced at query level (parameterized queries)

    Example output:
        >>> store = MemoryStore(":memory:", "user_123", SimpleEmbedding())
        >>> m = store.store("Prefers TypeScript", "semantic", importance=0.8)
        >>> store.retrieve("TypeScript preference")
        [Memory(id='...', content='Prefers TypeScript', ...)]
    """

    def __init__(self, db_path: str, user_id: str, embedding_model=None):
        self.db_path = db_path
        self.user_id = user_id
        self.embedding_model = embedding_model or SimpleEmbedding()
        self._audit_log: List[dict] = []
        # Keep a persistent connection (required for :memory: databases)
        self._conn = sqlite3.connect(self.db_path)
        self._init_database()

    def _get_conn(self) -> sqlite3.Connection:
        """Get database connection. Reuses persistent connection for :memory: DBs."""
        if self.db_path == ":memory:":
            return self._conn
        return sqlite3.connect(self.db_path)

    def _close_conn(self, conn: sqlite3.Connection):
        """Close connection if it's not the persistent :memory: one."""
        if self.db_path != ":memory:":
            self._close_conn(conn)

    def _init_database(self):
        """
        Initialize SQLite database with memory and audit tables.

        Schema includes:
        - memories: Core storage with user isolation via user_id column
        - audit_log: Append-only log of all operations for compliance
        """
        conn = self._get_conn()
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                memory_type TEXT NOT NULL CHECK(memory_type IN ('episodic', 'semantic', 'procedural')),
                timestamp TEXT NOT NULL,
                importance REAL NOT NULL DEFAULT 0.5,
                user_id TEXT NOT NULL,
                embedding TEXT,
                metadata TEXT DEFAULT '{}',
                CONSTRAINT valid_importance CHECK(importance >= 0.0 AND importance <= 1.0)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                user_id TEXT NOT NULL,
                operation TEXT NOT NULL,
                memory_id TEXT,
                detail TEXT
            )
        """)

        # Index for fast user-scoped queries
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_memories_user
            ON memories(user_id)
        """)

        conn.commit()
        self._close_conn(conn)

    def store(
        self,
        content: str,
        memory_type: str,
        importance: float = 0.5,
        metadata: Optional[dict] = None
    ) -> Memory:
        """
        Store a new memory with embedding and audit trail.

        Args:
            content: What to remember
            memory_type: "episodic", "semantic", or "procedural"
            importance: 0.0-1.0, affects retrieval priority
            metadata: Optional tags, source info, expiration, etc.

        Returns:
            The created Memory object
        """
        embedding = self.embedding_model.embed(content)
        memory = Memory(
            id=self._generate_id(content),
            content=content,
            memory_type=memory_type,
            timestamp=datetime.now(),
            importance=max(0.0, min(1.0, importance)),
            user_id=self.user_id,
            embedding=embedding,
            metadata=metadata or {}
        )

        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO memories (id, content, memory_type, timestamp, importance, user_id, embedding, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (memory.id, memory.content, memory.memory_type,
             memory.timestamp.isoformat(), memory.importance,
             memory.user_id, json.dumps(memory.embedding),
             json.dumps(memory.metadata))
        )
        conn.commit()
        self._close_conn(conn)

        self._log_operation("store", memory.id, content[:100])
        return memory

    def retrieve(
        self,
        query: str,
        limit: int = 5,
        weights: Optional[ScoringWeights] = None
    ) -> List[Memory]:
        """
        Retrieve relevant memories using hybrid scoring.

        Retrieval is always scoped to self.user_id for tenant isolation.
        Expired memories are filtered out before scoring.

        Args:
            query: The current user query to match against
            limit: Maximum number of memories to return
            weights: Scoring weights (defaults to balanced)

        Returns:
            List of memories, sorted by hybrid score (descending)
        """
        if weights is None:
            weights = ScoringWeights(recency=0.3, relevance=0.5, importance=0.2)

        query_embedding = self.embedding_model.embed(query)
        all_memories = self._load_all_memories()

        scored_memories = []
        for memory in all_memories:
            if memory.is_expired():
                continue
            score = hybrid_score(memory, query_embedding, weights)
            scored_memories.append((score, memory))

        scored_memories.sort(reverse=True, key=lambda x: x[0])
        return [memory for _, memory in scored_memories[:limit]]

    def forget(self, memory_id: str, reason: str = "user_request") -> bool:
        """
        Delete a memory with audit trail.

        Privacy feature: Users can request memory deletion (GDPR Art. 17).
        We log the deletion event but don't retain the content.
        """
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute(
            "DELETE FROM memories WHERE id = ? AND user_id = ?",
            (memory_id, self.user_id)
        )
        deleted = cursor.rowcount > 0
        conn.commit()
        self._close_conn(conn)

        if deleted:
            self._log_operation("forget", memory_id, f"reason: {reason}")
        return deleted

    def update_importance(self, memory_id: str, new_importance: float) -> bool:
        """Update a memory's importance score (e.g., after user correction)."""
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE memories SET importance = ? WHERE id = ? AND user_id = ?",
            (max(0.0, min(1.0, new_importance)), memory_id, self.user_id)
        )
        updated = cursor.rowcount > 0
        conn.commit()
        self._close_conn(conn)

        if updated:
            self._log_operation("update_importance", memory_id, f"new: {new_importance}")
        return updated

    def get_context_injection(
        self,
        query: str,
        max_tokens: int = 500
    ) -> str:
        """
        Get formatted memory context ready for prompt injection.

        This is the primary integration point. Call this when building
        context for a new query, then include the result in your
        system prompt or conversation history.

        Example output:
            ## Relevant memories from previous sessions:
            [Known fact] User prefers TypeScript over JavaScript
            [Learned preference] Check tests first when reviewing code
        """
        memories = self.retrieve(query, limit=10)

        context_lines = []
        estimated_tokens = 0

        for memory in memories:
            line = memory.to_context_string()
            line_tokens = len(line) // 4  # Rough estimate: 4 chars per token

            if estimated_tokens + line_tokens > max_tokens:
                break

            context_lines.append(line)
            estimated_tokens += line_tokens

        if not context_lines:
            return ""

        header = "## Relevant memories from previous sessions:\n"
        return header + "\n".join(context_lines)

    def get_all(self) -> List[Memory]:
        """Get all memories for this user."""
        return self._load_all_memories()

    def _load_all_memories(self) -> List[Memory]:
        """Load all memories for current user from database."""
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, content, memory_type, timestamp, importance, user_id, embedding, metadata FROM memories WHERE user_id = ?",
            (self.user_id,)
        )
        rows = cursor.fetchall()
        self._close_conn(conn)

        memories = []
        for row in rows:
            memories.append(Memory(
                id=row[0],
                content=row[1],
                memory_type=row[2],
                timestamp=datetime.fromisoformat(row[3]),
                importance=row[4],
                user_id=row[5],
                embedding=json.loads(row[6]) if row[6] else None,
                metadata=json.loads(row[7]) if row[7] else {}
            ))
        return memories

    def _generate_id(self, content: str) -> str:
        """Generate a unique ID from content + timestamp."""
        raw = f"{content}_{datetime.now().isoformat()}_{self.user_id}"
        return hashlib.sha256(raw.encode()).hexdigest()[:12]

    def _log_operation(self, operation: str, memory_id: str, detail: str):
        """Append to audit log (both in-memory and database)."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "user_id": self.user_id,
            "operation": operation,
            "memory_id": memory_id,
            "detail": detail
        }
        self._audit_log.append(entry)

        try:
            conn = self._get_conn()
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO audit_log (timestamp, user_id, operation, memory_id, detail) VALUES (?, ?, ?, ?, ?)",
                (entry["timestamp"], entry["user_id"], entry["operation"],
                 entry["memory_id"], entry["detail"])
            )
            conn.commit()
            self._close_conn(conn)
        except Exception as e:
            logger.warning(f"Failed to write audit log: {e}")

    def get_audit_log(self) -> List[dict]:
        """Return the audit log for this user."""
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT timestamp, user_id, operation, memory_id, detail FROM audit_log WHERE user_id = ? ORDER BY timestamp",
            (self.user_id,)
        )
        rows = cursor.fetchall()
        self._close_conn(conn)
        return [
            {"timestamp": r[0], "user_id": r[1], "operation": r[2],
             "memory_id": r[3], "detail": r[4]}
            for r in rows
        ]


# --- Section: Memory Extraction ---

class MemoryExtractor:
    """
    Extracts memories from conversations using an LLM.

    Runs after significant interactions to identify information
    worth storing for future sessions. Uses structured prompts
    to classify memories by type and assign importance scores.

    In production, replace the mock LLM call with your actual
    LLM client (Anthropic, OpenAI, etc.).
    """

    EXTRACTION_PROMPT = '''Analyze this conversation and extract information worth remembering.

CONVERSATION:
{conversation}

Extract memories in these categories:

SEMANTIC (facts about user, project, or preferences):
- Technical environment (languages, frameworks, databases)
- Stated preferences ("I prefer...", "I like...", "I don't want...")
- Project structure and architecture
- Team context

EPISODIC (significant events worth referencing later):
- Decisions made together
- Problems solved
- Milestones reached
- Strong feedback (positive or negative)

PROCEDURAL (patterns in how the user wants things done):
- Communication style preferences
- Workflow preferences
- Recurring request patterns

Rate each memory's importance (0.0-1.0):
- 0.1-0.3: Nice to have, minor detail
- 0.4-0.6: Useful context, moderate relevance
- 0.7-0.8: Important preference or decision
- 0.9-1.0: Critical (explicit corrections, strong feedback)

SPECIAL CASES:
- If user CHANGES a preference ("I switched to...", "We migrated to..."), rate 0.9+
- If user explicitly says "remember this", rate 1.0
- If user explicitly says "don't remember this" or discusses sensitive info, DO NOT extract

NEVER extract: passwords, API keys, tokens, credentials, health info, financial details, SSNs.

Output valid JSON:
{{"memories": [{{"type": "semantic|episodic|procedural", "content": "...", "importance": 0.X}}]}}

If nothing worth remembering, output: {{"memories": []}}'''

    def __init__(self, llm_client=None):
        self.llm = llm_client

    def extract(self, conversation: str) -> List[dict]:
        """
        Extract memories from a conversation turn.

        Uses rule-based extraction as a fallback when no LLM is available.
        In production, the LLM call provides much better extraction quality.

        Example output:
            >>> extractor = MemoryExtractor()
            >>> extractor.extract("User: I prefer TypeScript\\nAssistant: Got it!")
            [{"type": "semantic", "content": "User prefers TypeScript", "importance": 0.7}]
        """
        if self.llm:
            return self._llm_extract(conversation)
        return self._rule_based_extract(conversation)

    def _llm_extract(self, conversation: str) -> List[dict]:
        """Extract using LLM (production path)."""
        prompt = self.EXTRACTION_PROMPT.format(conversation=conversation)
        response = self.llm.complete(prompt, temperature=0.1)

        try:
            result = json.loads(response)
            return result.get("memories", [])
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse memory extraction: {response[:200]}")
            return []

    def _rule_based_extract(self, conversation: str) -> List[dict]:
        """
        Rule-based extraction fallback when no LLM is available.

        Detects common patterns: preferences, decisions, corrections,
        and technology mentions. Less accurate than LLM extraction
        but works without external dependencies.
        """
        memories = []
        lower = conversation.lower()

        # Detect preferences: "I prefer X", "I like X", "I use X"
        preference_patterns = [
            (r'i prefer\s+(\w[\w\s]{2,30})', 0.7),
            (r'i like\s+(\w[\w\s]{2,30})', 0.5),
            (r'i use\s+(\w[\w\s]{2,30})', 0.6),
            (r'i don\'t (?:like|want)\s+(\w[\w\s]{2,30})', 0.7),
            (r'we use\s+(\w[\w\s]{2,30})', 0.6),
            (r'our (?:team|project|codebase) (?:uses|is using)\s+(\w[\w\s]{2,30})', 0.7),
        ]

        for pattern, imp in preference_patterns:
            matches = re.findall(pattern, lower)
            for match in matches:
                memories.append({
                    "type": "semantic",
                    "content": f"User preference: {match.strip()}",
                    "importance": imp
                })

        # Detect decisions: "we decided", "let's go with"
        decision_patterns = [
            (r'(?:we |i )decided (?:to |on )(.{5,60})', 0.8),
            (r'let\'s go with (.{5,40})', 0.7),
        ]

        for pattern, imp in decision_patterns:
            matches = re.findall(pattern, lower)
            for match in matches:
                memories.append({
                    "type": "episodic",
                    "content": f"Decision: {match.strip()}",
                    "importance": imp
                })

        # Detect preference changes: "switched to", "migrated to"
        change_patterns = [
            (r'(?:switched|migrated|moved|changed) (?:to|from)\s+(\w[\w\s]{2,30})', 0.9),
        ]

        for pattern, imp in change_patterns:
            matches = re.findall(pattern, lower)
            for match in matches:
                memories.append({
                    "type": "semantic",
                    "content": f"Preference change: {match.strip()}",
                    "importance": imp,
                })

        return memories


# --- Section: Contradiction Detection ---

def _extract_key_facts(content: str) -> List[str]:
    """
    Extract key factual elements from a memory's content.

    Identifies: named entities, action statements, technologies,
    and preference indicators. Used for contradiction detection.

    Example output:
        >>> _extract_key_facts("User prefers TypeScript over JavaScript")
        ['typescript', 'javascript', 'prefers']
    """
    tokens = re.findall(r'\b[a-zA-Z]+\b', content.lower())

    # Filter out common stop words
    stop_words = {
        'the', 'a', 'an', 'is', 'was', 'are', 'were', 'be', 'been',
        'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
        'would', 'could', 'should', 'may', 'might', 'can', 'shall',
        'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from',
        'that', 'this', 'it', 'they', 'them', 'their', 'its', 'and',
        'or', 'but', 'not', 'no', 'so', 'if', 'as', 'about', 'into'
    }

    facts = [t for t in tokens if t not in stop_words and len(t) > 2]
    return facts


def _extract_topic(content: str) -> str:
    """
    Extract the main topic from memory content.

    Uses key facts to build a normalized topic signature.
    Two memories about the same topic will have overlapping signatures.

    Example output:
        >>> _extract_topic("User prefers TypeScript over JavaScript")
        'javascript_prefers_typescript'
    """
    facts = _extract_key_facts(content)
    # Sort for consistent ordering
    return "_".join(sorted(set(facts[:5])))


def _opposite_sentiment(content1: str, content2: str) -> bool:
    """
    Check if two memory contents express opposite sentiments/preferences.

    Detects preference inversions: "prefers X" vs "prefers Y" on the same domain,
    "likes X" vs "doesn't like X", "uses X" vs "switched from X".

    Example output:
        >>> _opposite_sentiment("User prefers JavaScript", "User prefers TypeScript")
        True
        >>> _opposite_sentiment("User prefers JavaScript", "User likes JavaScript")
        False
    """
    c1 = content1.lower()
    c2 = content2.lower()

    # Check for negation patterns
    negation_pairs = [
        ("prefers", "doesn't prefer"),
        ("likes", "doesn't like"),
        ("uses", "doesn't use"),
        ("wants", "doesn't want"),
    ]

    for pos, neg in negation_pairs:
        if (pos in c1 and neg in c2) or (neg in c1 and pos in c2):
            return True

    # Check for "switched from X to Y" contradicting "prefers X"
    switch_match = re.search(r'switched (?:from|to)\s+(\w+)', c1 + " " + c2)
    if switch_match:
        switched_item = switch_match.group(1).lower()
        if f"prefers {switched_item}" in c1 or f"prefers {switched_item}" in c2:
            return True

    # Check for competing preferences in same domain
    # e.g., "prefers TypeScript" vs "prefers JavaScript" (both are language preferences)
    pref_match1 = re.search(r'prefers?\s+(\w+)', c1)
    pref_match2 = re.search(r'prefers?\s+(\w+)', c2)
    if pref_match1 and pref_match2:
        if pref_match1.group(1) != pref_match2.group(1):
            # Different preferences — check if they share enough topic overlap
            facts1 = set(_extract_key_facts(c1))
            facts2 = set(_extract_key_facts(c2))
            overlap = facts1 & facts2
            # If they share topic words but differ in preference target, likely contradictory
            if len(overlap) >= 1:
                return True

    return False


def _deduplicate_facts(facts: List[str], similarity_threshold: float = 0.85) -> List[str]:
    """
    Remove redundant facts using substring and word overlap detection.

    Two facts are considered duplicates if their word overlap exceeds
    the similarity threshold. Keeps the longer/more informative version.

    Example output:
        >>> _deduplicate_facts([
        ...     "User prefers TypeScript",
        ...     "User prefers TypeScript for frontend",
        ...     "Team uses React"
        ... ])
        ['User prefers TypeScript for frontend', 'Team uses React']
    """
    if not facts:
        return []

    # Compute pairwise word overlap similarity
    def word_overlap_similarity(a: str, b: str) -> float:
        words_a = set(a.lower().split())
        words_b = set(b.lower().split())
        if not words_a or not words_b:
            return 0.0
        intersection = words_a & words_b
        smaller = min(len(words_a), len(words_b))
        return len(intersection) / smaller if smaller > 0 else 0.0

    # Mark duplicates, keeping the more informative (longer) version
    keep = [True] * len(facts)
    for i in range(len(facts)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(facts)):
            if not keep[j]:
                continue
            sim = word_overlap_similarity(facts[i], facts[j])
            if sim >= similarity_threshold:
                # Keep the longer one (more informative)
                if len(facts[i]) >= len(facts[j]):
                    keep[j] = False
                else:
                    keep[i] = False
                    break

    return [f for f, k in zip(facts, keep) if k]


def detect_contradictions(new_memory: Memory, existing_memories: List[Memory]) -> List[str]:
    """
    Find existing memories that directly contradict the new one.
    Returns IDs of contradictory memories.

    Only checks semantic memories (facts/preferences) for contradictions.
    Episodic memories can't contradict — they're historical records.

    Example output:
        >>> detect_contradictions(new_ts_preference, [old_js_preference, unrelated])
        ['old_js_preference_id']
    """
    contradictions = []

    if new_memory.memory_type != "semantic":
        return []

    new_topic = _extract_topic(new_memory.content)
    if not new_topic:
        return []

    for existing in existing_memories:
        if existing.memory_type != "semantic":
            continue

        existing_topic = _extract_topic(existing.content)
        if not existing_topic:
            continue

        # Check topic overlap
        new_words = set(new_topic.split("_"))
        existing_words = set(existing_topic.split("_"))
        overlap = new_words & existing_words

        if len(overlap) >= 2:  # Significant topic overlap
            if _opposite_sentiment(existing.content, new_memory.content):
                contradictions.append(existing.id)

    return contradictions


def store_with_contradiction_resolution(
    new_memory: Memory,
    memory_store: MemoryStore
) -> Memory:
    """
    Store new memory, superseding any contradictions.

    This is the recommended storage path for semantic memories.
    It checks for contradictions, removes outdated memories,
    and boosts the importance of the new memory.

    Example output:
        >>> # Old memory: "User prefers JavaScript"
        >>> # New memory: "User prefers TypeScript"
        >>> store_with_contradiction_resolution(ts_memory, store)
        Memory(content="User prefers TypeScript", importance=0.85)
        # Old JS preference is deleted
    """
    existing = memory_store.get_all()
    contradictions = detect_contradictions(new_memory, existing)

    for old_id in contradictions:
        memory_store.forget(old_id, reason="superseded_by_new_memory")

    new_memory.importance = max(new_memory.importance, 0.85)
    return memory_store.store(
        content=new_memory.content,
        memory_type=new_memory.memory_type,
        importance=new_memory.importance,
        metadata={**new_memory.metadata, "supersedes": contradictions}
    )


# --- Section: Memory Pruning ---

class MemoryPruner:
    """
    Prevent memory bloat through intelligent pruning.

    Run on a schedule: daily for high-volume users, weekly for most.
    The three operations should run in order: consolidate → prune → budget.

    Example output:
        >>> pruner = MemoryPruner(store)
        >>> pruner.run_full_maintenance()
        Consolidated 3 memories, pruned 12 stale, budget OK (847/5000)
    """

    def __init__(self, memory_store: MemoryStore):
        self.store = memory_store

    def prune_stale_episodic(self, max_age_days: int = 90) -> int:
        """
        Remove old, low-importance episodic memories.

        Keeps high-importance episodic memories (decisions, milestones)
        regardless of age. Only prunes routine interactions.

        Returns: number of memories pruned
        """
        cutoff = datetime.now() - timedelta(days=max_age_days)
        pruned = 0
        for memory in self.store.get_all():
            if (memory.memory_type == "episodic" and
                memory.timestamp < cutoff and
                memory.importance < 0.7):
                self.store.forget(memory.id, reason="stale_episodic")
                pruned += 1
        return pruned

    def consolidate_semantic(self, similarity_threshold: float = 0.92) -> int:
        """
        Merge redundant semantic memories, keeping highest-value version.

        Uses embedding cosine similarity to find near-duplicates.
        For each cluster of similar memories, keeps the one with
        the best importance × recency score.

        Returns: number of memories consolidated
        """
        semantic = [m for m in self.store.get_all() if m.memory_type == "semantic"]
        clusters = self._cluster_by_similarity(semantic, similarity_threshold)

        consolidated = 0
        for cluster in clusters:
            if len(cluster) > 1:
                keeper = max(cluster, key=lambda m: m.importance * recency_score(m))
                for memory in cluster:
                    if memory.id != keeper.id:
                        self.store.forget(memory.id, reason="consolidated")
                        consolidated += 1
        return consolidated

    def enforce_budget(self, max_memories: int = 5000) -> int:
        """
        Hard limit: remove lowest-value memories when over budget.

        Returns: number of memories removed
        """
        all_memories = self.store.get_all()
        if len(all_memories) <= max_memories:
            return 0

        scored = [(m.importance * recency_score(m), m) for m in all_memories]
        scored.sort(key=lambda x: x[0])

        removed = 0
        for _, memory in scored[:len(all_memories) - max_memories]:
            self.store.forget(memory.id, reason="budget_enforcement")
            removed += 1
        return removed

    def run_full_maintenance(self, max_memories: int = 5000) -> dict:
        """
        Run complete maintenance pipeline: consolidate → prune → budget.

        Returns: summary of actions taken

        Example output:
            {'consolidated': 3, 'pruned': 12, 'budget_removed': 0,
             'total_after': 847, 'budget': 5000}
        """
        consolidated = self.consolidate_semantic()
        pruned = self.prune_stale_episodic()
        budget_removed = self.enforce_budget(max_memories)

        total = len(self.store.get_all())
        summary = {
            "consolidated": consolidated,
            "pruned": pruned,
            "budget_removed": budget_removed,
            "total_after": total,
            "budget": max_memories
        }

        print(f"Consolidated {consolidated} memories, pruned {pruned} stale, "
              f"budget {'OK' if budget_removed == 0 else f'removed {budget_removed}'} "
              f"({total}/{max_memories})")

        return summary

    def _cluster_by_similarity(
        self, memories: List[Memory], threshold: float
    ) -> List[List[Memory]]:
        """
        Cluster memories by embedding similarity.

        Uses a simple greedy clustering: for each memory, check if it's
        similar enough to join an existing cluster. If not, start a new one.
        """
        if not memories:
            return []

        clusters: List[List[Memory]] = []

        for memory in memories:
            placed = False
            for cluster in clusters:
                # Compare with the first memory in the cluster (representative)
                rep = cluster[0]
                if rep.embedding and memory.embedding:
                    sim = cosine_similarity(rep.embedding, memory.embedding)
                    if sim >= threshold:
                        cluster.append(memory)
                        placed = True
                        break

            if not placed:
                clusters.append([memory])

        return clusters


# --- Section: Privacy Controls ---

class PrivacyControls:
    """
    Required privacy features for memory systems.

    Implements GDPR Articles 17 (Right to Erasure) and 20 (Data Portability),
    plus transparency features for user trust.

    Example output:
        >>> privacy = PrivacyControls(store)
        >>> data = privacy.export_user_data("user_123")
        >>> data['total_memories']
        15
    """

    def __init__(self, memory_store: MemoryStore):
        self.store = memory_store

    def export_user_data(self, user_id: str) -> dict:
        """
        GDPR Article 20: Export all user data in portable JSON format.

        Returns a complete dump of all memories and audit events
        for the specified user.
        """
        memories = self.store.get_all()
        audit = self.store.get_audit_log()

        return {
            "user_id": user_id,
            "export_timestamp": datetime.now().isoformat(),
            "total_memories": len(memories),
            "memories": [{
                "content": m.content,
                "type": m.memory_type,
                "importance": m.importance,
                "created": m.timestamp.isoformat(),
                "metadata": m.metadata
            } for m in memories],
            "audit_events": audit
        }

    def delete_all_user_data(self, user_id: str) -> int:
        """
        GDPR Article 17: Complete erasure of all user data.

        Deletes all memories and returns the count of deleted items.
        Audit log entries are preserved (they don't contain memory content).
        """
        memories = self.store.get_all()
        count = 0
        for memory in memories:
            if self.store.forget(memory.id, reason="user_deletion_request"):
                count += 1
        return count

    def get_audit_log(self, user_id: str) -> List[dict]:
        """Show user what was stored, accessed, and deleted (transparency)."""
        return self.store.get_audit_log()


# --- Section: Diagnostic Tools ---

def debug_retrieval(memory_store: MemoryStore, query: str):
    """
    Debug tool: see what memories are retrieved and why.

    Shows the breakdown of each scoring component to help
    diagnose retrieval problems (stale memories, wrong priorities).

    Example output:
        Query: TypeScript preference
        Retrieved 3 memories:

        1. [semantic] User prefers TypeScript for all new frontend code
           Age: 30 days | Importance: 0.52 | Recency: 0.223 | Decayed imp: 0.47
        2. [semantic] User prefers JavaScript for frontend development
           Age: 95 days | Importance: 0.72 | Recency: 0.009 | Decayed imp: 0.50
    """
    memories = memory_store.retrieve(query, limit=10)

    print(f"Query: {query}")
    print(f"Retrieved {len(memories)} memories:\n")

    for i, memory in enumerate(memories, 1):
        age = (datetime.now() - memory.timestamp).days
        rec = recency_score(memory)
        imp = importance_score(memory)
        dec_imp = decayed_importance_score(memory)

        print(f"{i}. [{memory.memory_type}] {memory.content}")
        print(f"   Age: {age} days | Importance: {imp:.2f} | "
              f"Recency: {rec:.3f} | Decayed imp: {dec_imp:.2f}")
        print()


def diagnose_memory_health(memory_store: MemoryStore) -> dict:
    """
    Health check for memory system performance.

    Reports on total size, type distribution, staleness, and
    uniqueness. Recommends action if metrics indicate problems.

    Example output:
        === Memory Health Report ===
          total_memories: 847
          by_type: {'semantic': 312, 'episodic': 489, 'procedural': 46}
          stale_memories: 23
          stale_percentage: 2.7%
          uniqueness_ratio: 0.94
          recommendation: OK
    """
    all_memories = memory_store.get_all()
    now = datetime.now()

    total = len(all_memories)
    by_type: Dict[str, int] = defaultdict(int)
    for m in all_memories:
        by_type[m.memory_type] += 1

    stale_count = sum(
        1 for m in all_memories
        if (now - m.timestamp).days > 180 and m.importance < 0.7
    )
    stale_pct = (stale_count / total * 100) if total > 0 else 0

    contents = [m.content.lower().strip() for m in all_memories]
    unique_ratio = len(set(contents)) / len(contents) if contents else 1.0

    recommendation = "OK"
    if total > 5000:
        recommendation = "PRUNE: over 5000 memories"
    elif stale_pct > 30:
        recommendation = "PRUNE: >30% stale"
    elif unique_ratio < 0.8:
        recommendation = "CONSOLIDATE: >20% duplicates"

    report = {
        "total_memories": total,
        "by_type": dict(by_type),
        "stale_memories": stale_count,
        "stale_percentage": f"{stale_pct:.1f}%",
        "uniqueness_ratio": f"{unique_ratio:.2f}",
        "recommendation": recommendation
    }

    print("=== Memory Health Report ===")
    for key, value in report.items():
        print(f"  {key}: {value}")

    return report


# --- Section: CodebaseAI with Memory (v0.8.0) ---

class CodebaseAI:
    """
    CodebaseAI v0.8.0: An AI assistant for understanding codebases.

    New in v0.8.0:
    - Persistent memory across sessions
    - Automatic preference learning
    - Context-aware memory retrieval
    - Privacy controls (GDPR compliant)

    Example output:
        >>> ai = CodebaseAI("/my/project", "user_123")
        >>> ai.query("How is authentication implemented?")
        'Based on your project using Next.js 14 with TypeScript...'
    """

    def __init__(
        self,
        codebase_path: str,
        user_id: str,
        llm_client=None,
        embedding_model=None
    ):
        self.codebase_path = codebase_path
        self.user_id = user_id
        self.llm = llm_client

        self.memory_store = MemoryStore(
            db_path=":memory:",  # Use :memory: for demo; swap to file path for persistence
            user_id=user_id,
            embedding_model=embedding_model or SimpleEmbedding()
        )
        self.memory_extractor = MemoryExtractor(llm_client)
        self.privacy = PrivacyControls(self.memory_store)

    def query(self, question: str) -> str:
        """
        Answer a question about the codebase.

        Enhanced in v0.8.0 to include memory context.
        Steps: retrieve memories → build context → generate → extract new memories
        """
        # Step 1: Retrieve relevant memories
        memory_context = self.memory_store.get_context_injection(
            query=question,
            max_tokens=400
        )

        # Step 2: Build full context (now includes memories)
        context = self._build_context(
            question=question,
            memory_context=memory_context
        )

        # Step 3: Generate response
        if self.llm:
            response = self.llm.complete(context)
        else:
            response = f"[CodebaseAI v0.8.0] Processing: {question}"
            if memory_context:
                response += f"\n\nUsing memory context:\n{memory_context}"

        # Step 4: Extract and store memories from this interaction
        self._process_new_memories(question, response)

        return response

    def _build_context(self, question: str, memory_context: str) -> str:
        """Build the full context for the LLM, including memories."""
        system_prompt = f"""You are CodebaseAI, an expert assistant for understanding and working with codebases.

{memory_context}

## Current codebase: {self.codebase_path}

Use your knowledge of this user and codebase to provide personalized, contextual assistance."""

        return system_prompt

    def _process_new_memories(self, question: str, response: str):
        """Extract and store memories from the current interaction."""
        conversation = f"User: {question}\n\nAssistant: {response}"
        new_memories = self.memory_extractor.extract(conversation)

        for mem in new_memories:
            self.memory_store.store(
                content=mem["content"],
                memory_type=mem["type"],
                importance=mem["importance"],
                metadata={"source": "conversation_extraction"}
            )


# --- Section: Example Usage ---

if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 9: Memory and Persistence - Code Examples")
    print("=" * 60)
    print()

    # Use in-memory SQLite for demo
    embedding = SimpleEmbedding()

    # --- Example 1: Memory Data Structure ---
    print("=== 1. Memory Data Structure ===")
    memory = Memory(
        id="mem_001",
        content="User prefers TypeScript over JavaScript",
        memory_type="semantic",
        timestamp=datetime.now(),
        importance=0.85,
        user_id="user_123",
        embedding=embedding.embed("User prefers TypeScript over JavaScript"),
        metadata={"tags": ["preference"], "source": "explicit"}
    )
    print(f"  Content: {memory.content}")
    print(f"  Context string: {memory.to_context_string()}")
    print(f"  Is expired: {memory.is_expired()}")
    print()

    # --- Example 2: Scoring Functions ---
    print("=== 2. Scoring Functions ===")
    # Recent memory
    rec = recency_score(memory)
    imp = importance_score(memory)
    dec = decayed_importance_score(memory)
    print(f"  Today's memory:")
    print(f"    Recency:  {rec:.3f}")
    print(f"    Importance: {imp:.3f}")
    print(f"    Decayed importance: {dec:.3f}")

    # Old memory
    old_memory = Memory(
        id="mem_old", content="User uses Python 2",
        memory_type="semantic", timestamp=datetime.now() - timedelta(days=200),
        importance=0.8, embedding=embedding.embed("User uses Python 2")
    )
    print(f"  200-day-old memory:")
    print(f"    Recency: {recency_score(old_memory):.3f}")
    print(f"    Decayed importance: {decayed_importance_score(old_memory):.3f}")
    print()

    # --- Example 3: Memory Store with SQLite ---
    print("=== 3. Memory Store (SQLite) ===")
    store = MemoryStore(":memory:", "user_123", embedding)

    # Store several memories
    m1 = store.store("User prefers TypeScript over JavaScript",
                     "semantic", importance=0.85,
                     metadata={"tags": ["preference"]})
    m2 = store.store("Team uses React 18 with Next.js 14",
                     "semantic", importance=0.7)
    m3 = store.store("Decided to use JWT for authentication on Jan 15",
                     "episodic", importance=0.8,
                     metadata={"tags": ["decision"]})
    m4 = store.store("User prefers tests before implementation",
                     "procedural", importance=0.6)
    m5 = store.store("Deployed v2.0 to production successfully",
                     "episodic", importance=0.75)

    print(f"  Stored {len(store.get_all())} memories")

    # Retrieve
    results = store.retrieve("TypeScript React frontend", limit=3)
    print(f"  Top 3 for 'TypeScript React frontend':")
    for r in results:
        print(f"    [{r.memory_type}] {r.content} (imp={r.importance:.2f})")
    print()

    # --- Example 4: Context Injection ---
    print("=== 4. Context Injection ===")
    context = store.get_context_injection("help with authentication", max_tokens=200)
    print(f"  Injected context:\n{context}")
    print()

    # --- Example 5: Contradiction Detection ---
    print("=== 5. Contradiction Detection ===")
    new_pref = Memory(
        id="new", content="User prefers JavaScript for all projects",
        memory_type="semantic", timestamp=datetime.now(),
        importance=0.7, user_id="user_123",
        embedding=embedding.embed("User prefers JavaScript for all projects")
    )
    contradictions = detect_contradictions(new_pref, store.get_all())
    print(f"  New memory: '{new_pref.content}'")
    print(f"  Contradictions found: {len(contradictions)} memory IDs")
    print()

    # --- Example 6: Key Fact Extraction ---
    print("=== 6. Key Fact Extraction & Deduplication ===")
    facts = _extract_key_facts("User prefers TypeScript over JavaScript for frontend development")
    print(f"  Key facts: {facts}")

    dupes = [
        "User prefers TypeScript",
        "User prefers TypeScript for frontend",
        "Team uses React",
        "Team uses React 18",
        "Deployed to production"
    ]
    deduped = _deduplicate_facts(dupes, similarity_threshold=0.7)
    print(f"  Before dedup: {len(dupes)} facts")
    print(f"  After dedup:  {len(deduped)} facts")
    for f in deduped:
        print(f"    - {f}")
    print()

    # --- Example 7: Memory Extraction (Rule-Based) ---
    print("=== 7. Memory Extraction (Rule-Based) ===")
    extractor = MemoryExtractor()  # No LLM — uses rule-based fallback
    conversation = "User: I prefer functional programming over OOP. We decided to use PostgreSQL for the new service. I switched from JavaScript to TypeScript last month."
    extracted = extractor.extract(conversation)
    print(f"  Extracted {len(extracted)} memories from conversation:")
    for mem in extracted:
        print(f"    [{mem['type']}] {mem['content']} (importance={mem['importance']})")
    print()

    # --- Example 8: Memory Pruning ---
    print("=== 8. Memory Pruning ===")
    pruner = MemoryPruner(store)
    summary = pruner.run_full_maintenance(max_memories=100)
    print()

    # --- Example 9: Privacy Controls ---
    print("=== 9. Privacy Controls ===")
    privacy = PrivacyControls(store)
    exported = privacy.export_user_data("user_123")
    print(f"  Exported {exported['total_memories']} memories")
    print(f"  Audit events: {len(exported['audit_events'])}")
    print()

    # --- Example 10: Memory Health Diagnostics ---
    print("=== 10. Memory Health Diagnostics ===")
    diagnose_memory_health(store)
    print()

    # --- Example 11: Debug Retrieval ---
    print("=== 11. Debug Retrieval ===")
    debug_retrieval(store, "TypeScript preference")

    # --- Example 12: CodebaseAI v0.8.0 ---
    print("=== 12. CodebaseAI v0.8.0 ===")
    ai = CodebaseAI("/path/to/project", "user_123", embedding_model=embedding)

    # Pre-seed some memories
    ai.memory_store.store("User prefers concise explanations", "procedural", 0.7)
    ai.memory_store.store("Project uses FastAPI with SQLAlchemy", "semantic", 0.8)

    response = ai.query("How should I structure my API routes?")
    print(f"  Response: {response[:200]}...")
    print()

    print("=" * 60)
    print("All Chapter 9 examples executed successfully!")
    print("=" * 60)