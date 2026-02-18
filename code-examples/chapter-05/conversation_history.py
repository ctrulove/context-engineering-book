"""Chapter 5: Managing Conversation History — Code Examples from Context Engineering book."""

import json
import uuid
from datetime import datetime
from typing import Optional, Any


# --- Section: Naive History (Inefficient) ---

def naive_history(messages):
    """Don't do this in production."""
    return "\n".join([
        f"{m['role']}: {m['content']}"
        for m in messages
    ])


# --- Section: Sliding Window Memory ---

class SlidingWindowMemory:
    """Keep only recent messages in context."""

    def __init__(self, max_messages: int = 10, max_tokens: int = 4000):
        self.max_messages = max_messages
        self.max_tokens = max_tokens
        self.messages = []

    def add(self, role: str, content: str):
        """Add a message and enforce limits."""
        self.messages.append({"role": role, "content": content})
        self._enforce_limits()

    def _enforce_limits(self):
        """Keep conversation within bounds."""
        # First: message count limit
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]

        # Second: token limit (approximate)
        while self._estimate_tokens() > self.max_tokens and len(self.messages) > 2:
            self.messages.pop(0)

    def _estimate_tokens(self) -> int:
        """Rough token estimate (4 chars ≈ 1 token)."""
        return sum(len(m["content"]) // 4 for m in self.messages)

    def get_messages(self) -> list:
        """Return messages for API call."""
        return self.messages.copy()


# --- Section: Summarizing Memory ---

class SummarizingMemory:
    """Compress old messages into summaries."""

    def __init__(self, llm_client, active_window: int = 6, summary_threshold: int = 10):
        self.llm = llm_client
        self.active_window = active_window  # Keep this many recent messages
        self.summary_threshold = summary_threshold  # Summarize when exceeding this
        self.messages = []
        self.summaries = []

    def add(self, role: str, content: str):
        """Add message, compress if needed."""
        self.messages.append({"role": role, "content": content})

        if len(self.messages) >= self.summary_threshold:
            self._compress_old_messages()

    def _compress_old_messages(self):
        """Summarize older messages to reclaim tokens."""
        # Keep recent messages active
        to_summarize = self.messages[:-self.active_window]
        self.messages = self.messages[-self.active_window:]

        if not to_summarize:
            return

        # Format for summarization
        conversation = "\n".join([
            f"{m['role']}: {m['content'][:200]}..."
            if len(m['content']) > 200 else f"{m['role']}: {m['content']}"
            for m in to_summarize
        ])

        # Generate summary
        summary = self.llm.complete(
            f"Summarize this conversation segment concisely. "
            f"Preserve key facts, decisions, and any unresolved questions:\n\n"
            f"{conversation}\n\nSummary:"
        )

        self.summaries.append({
            "text": summary,
            "message_count": len(to_summarize),
            "timestamp": datetime.utcnow().isoformat()
        })

    def get_context(self) -> str:
        """Build context from summaries + active messages."""
        parts = []

        # Add summaries of older conversation
        if self.summaries:
            parts.append("=== Previous Discussion ===")
            # Keep last 3 summaries to bound growth
            for summary in self.summaries[-3:]:
                parts.append(summary["text"])
            parts.append("")

        # Add active messages
        if self.messages:
            parts.append("=== Recent Messages ===")
            for m in self.messages:
                parts.append(f"{m['role']}: {m['content']}")

        return "\n".join(parts)


# --- Section: Tiered Memory ---

class TieredMemory:
    """Three-tier memory: active, summarized, archived."""

    def __init__(self, llm_client):
        self.llm = llm_client

        # Tier 1: Active (full messages, ~10 most recent)
        self.active_messages = []
        self.active_limit = 10

        # Tier 2: Summarized (compressed batches)
        self.summaries = []
        self.max_summaries = 5

        # Tier 3: Key facts (extracted important information)
        self.key_facts = []

    def add(self, role: str, content: str):
        """Add message, manage tiers."""
        self.active_messages.append({"role": role, "content": content})

        # Promote to Tier 2 when Tier 1 overflows
        if len(self.active_messages) > self.active_limit:
            self._promote_to_summary()

        # Archive Tier 2 when it overflows
        if len(self.summaries) > self.max_summaries:
            self._archive_oldest_summary()

    def _promote_to_summary(self):
        """Move oldest active messages to summary tier."""
        # Take oldest half of active messages
        to_summarize = self.active_messages[:self.active_limit // 2]
        self.active_messages = self.active_messages[self.active_limit // 2:]

        # Summarize - Placeholder implementation
        summary = self._summarize(to_summarize)
        self.summaries.append(summary)

    def _summarize(self, messages: list) -> str:
        """Placeholder - implement based on your setup."""
        # In production, use self.llm.complete() with proper prompt
        return f"Summary of {len(messages)} messages"

    def _extract_key_facts(self, summary: str) -> list:
        """Placeholder - implement based on your setup."""
        # In production, use NLP or LLM to extract facts
        return []

    def _deduplicate_facts(self, facts: list) -> list:
        """Placeholder - implement based on your setup."""
        return facts

    def _archive_oldest_summary(self):
        """Extract key facts from oldest summary, then discard it."""
        oldest = self.summaries.pop(0)

        # Extract any facts worth preserving permanently
        facts = self._extract_key_facts(oldest)
        self.key_facts.extend(facts)

        # Deduplicate and limit key facts
        self.key_facts = self._deduplicate_facts(self.key_facts)[-20:]

    def get_context(self, max_tokens: int = 4000) -> str:
        """Assemble context within token budget."""
        parts = []
        tokens_used = 0

        # Always include key facts (highest information density)
        if self.key_facts:
            facts_text = "Key facts: " + "; ".join(self.key_facts)
            parts.append(facts_text)
            tokens_used += len(facts_text) // 4

        # Add summaries if room
        summary_budget = (max_tokens - tokens_used) * 0.3
        for summary in reversed(self.summaries):  # Most recent first
            if tokens_used < summary_budget:
                parts.append(f"[Earlier]: {summary}")
                tokens_used += len(summary) // 4

        # Add active messages (always include most recent)
        parts.append("--- Recent ---")
        for m in self.active_messages:
            parts.append(f"{m['role']}: {m['content']}")

        return "\n".join(parts)

    def get_key_facts(self) -> list:
        """Placeholder - implement based on your setup."""
        return self.key_facts

    def set_key_facts(self, facts: list):
        """Placeholder - implement based on your setup."""
        self.key_facts = facts

    def reset(self):
        """Reset memory state."""
        self.active_messages = []
        self.summaries = []
        self.key_facts = []

    def estimate_tokens(self) -> int:
        """Estimate total tokens in memory."""
        total = sum(len(m["content"]) // 4 for m in self.active_messages)
        total += sum(len(s) // 4 for s in self.summaries)
        total += sum(len(f) // 4 for f in self.key_facts)
        return total


# --- Section: Topic Tracker for Reset Logic ---

class TopicTracker:
    """Track topic coherence for reset decisions."""

    def __init__(self):
        self.coherence_score = 1.0
        self.current_topic = None

    def is_major_shift(self, message: str) -> bool:
        """Placeholder - implement based on your setup."""
        # In production, use embeddings or NLP to detect topic shift
        return False

    def update(self, message: str):
        """Update topic tracking."""
        # Placeholder implementation
        pass


# --- Section: Conversation Manager with Reset Logic ---

class ConversationManager:
    """Manage conversation lifecycle including resets."""

    def __init__(self, memory):
        self.memory = memory
        self.topic_tracker = TopicTracker()

    def should_reset(self, new_message: str) -> bool:
        """Determine if conversation should reset."""

        # Explicit reset request
        reset_phrases = ["start over", "forget that", "new topic", "let's reset"]
        if any(phrase in new_message.lower() for phrase in reset_phrases):
            return True

        # Major topic shift
        if self.topic_tracker.is_major_shift(new_message):
            return True

        # Conversation too long with low coherence
        if (len(self.memory.active_messages) > 50 and
            self.topic_tracker.coherence_score < 0.3):
            return True

        return False

    def handle_message(self, role: str, content: str):
        """Process message with potential reset."""
        if self.should_reset(content):
            # Preserve key facts before reset
            preserved = self.memory.get_key_facts()
            self.memory.reset()
            self.memory.set_key_facts(preserved)

        self.memory.add(role, content)
        self.topic_tracker.update(content)


# --- Section: ConversationalCodebaseAI ---

class Response:
    """Placeholder response class."""
    def __init__(self, content: str, request_id: str, prompt_version: str, memory_stats: dict):
        self.content = content
        self.request_id = request_id
        self.prompt_version = prompt_version
        self.memory_stats = memory_stats


class ConversationalCodebaseAI:
    """CodebaseAI with conversation memory."""

    VERSION = "0.4.0"
    PROMPT_VERSION = "v2.1.0"
    SYSTEM_PROMPT = "You are a helpful coding assistant."

    def __init__(self, config=None):
        self.config = config or {}
        self.client = None  # Placeholder - implement based on your setup
        self.logger = None  # Placeholder - implement based on your setup

        # Conversation memory with tiered approach
        self.memory = TieredMemory(
            llm_client=self.client
        )

        # Track code files discussed
        self.code_context = {}  # filename -> content

    def ask(self, question: str, code: str = None) -> Response:
        """Ask a question in the context of ongoing conversation."""

        request_id = str(uuid.uuid4())[:8]

        # Update code context if new code provided
        if code:
            filename = self._extract_filename(question) or "current_file"
            self.code_context[filename] = code

        # Add user message to memory
        self.memory.add("user", question)

        # Build context: system prompt + history + code
        conversation_context = self.memory.get_context()
        code_context = self._format_code_context()

        # Log for debugging
        if self.logger:
            self.logger.info(json.dumps({
                "event": "request",
                "request_id": request_id,
                "memory_stats": {
                    "active_messages": len(self.memory.active_messages),
                    "summaries": len(self.memory.summaries),
                    "key_facts": len(self.memory.key_facts),
                },
                "code_files": list(self.code_context.keys()),
            }))

        # Build messages for API
        messages = [{
            "role": "user",
            "content": f"{conversation_context}\n\n{code_context}\n\nCurrent question: {question}"
        }]

        # Placeholder for API call
        assistant_response = "Response would come from API call"

        # Add assistant response to memory
        self.memory.add("assistant", assistant_response)

        return Response(
            content=assistant_response,
            request_id=request_id,
            prompt_version=self.PROMPT_VERSION,
            memory_stats=self._get_memory_stats()
        )

    def _extract_filename(self, question: str) -> Optional[str]:
        """Placeholder - implement based on your setup."""
        return None

    def _format_code_context(self) -> str:
        """Format tracked code files for context."""
        if not self.code_context:
            return ""

        parts = ["=== Code Files ==="]
        for filename, content in self.code_context.items():
            # Truncate very long files
            if len(content) > 2000:
                content = content[:2000] + "\n... [truncated]"
            parts.append(f"--- {filename} ---\n{content}")

        return "\n".join(parts)

    def reset_conversation(self, preserve_code: bool = True):
        """Reset conversation memory."""
        key_facts = self.memory.get_key_facts()
        self.memory.reset()

        # Optionally preserve key facts
        if key_facts:
            self.memory.set_key_facts(key_facts)

        # Optionally clear code context
        if not preserve_code:
            self.code_context = {}

        if self.logger:
            self.logger.info(json.dumps({
                "event": "conversation_reset",
                "preserved_facts": len(key_facts),
                "preserved_code": preserve_code,
            }))

    def get_conversation_stats(self) -> dict:
        """Return memory statistics for monitoring."""
        return {
            "active_messages": len(self.memory.active_messages),
            "summaries": len(self.memory.summaries),
            "key_facts": len(self.memory.key_facts),
            "code_files_tracked": len(self.code_context),
            "estimated_tokens": self.memory.estimate_tokens(),
        }

    def _get_memory_stats(self) -> dict:
        """Placeholder - implement based on your setup."""
        return self.get_conversation_stats()


# --- Section: Debugging Contradictions ---

def debug_contradiction(memory, contradicting_response):
    """Diagnose why model contradicted itself."""

    # Get the context that was sent
    context = memory.get_context()

    # Search for the original statement
    # (You need to know roughly what it said)
    original_claim = "use PostgreSQL"  # Example

    if original_claim not in context:
        return "DIAGNOSIS: Original statement was truncated or summarized away"

    # Check position in context
    position = context.find(original_claim)
    context_length = len(context)
    relative_position = position / context_length

    if 0.3 < relative_position < 0.7:
        return "DIAGNOSIS: Original statement is in the 'lost middle' zone"

    return "DIAGNOSIS: Statement is in context but model still contradicted it"


# --- Section: Decision Tracker ---

class DecisionTracker:
    """Track and reinforce key decisions to prevent contradictions."""

    def __init__(self):
        self.decisions = []  # List of firm decisions

    def record_decision(self, topic: str, decision: str):
        """Record a firm decision."""
        self.decisions.append({
            "topic": topic,
            "decision": decision,
            "timestamp": datetime.utcnow().isoformat(),
            "final": True
        })

    def get_decisions_context(self) -> str:
        """Format decisions for injection into context."""
        if not self.decisions:
            return ""

        lines = ["=== Established Decisions (Do Not Contradict) ==="]
        for d in self.decisions:
            lines.append(f"- {d['topic']}: {d['decision']}")
        return "\n".join(lines)

    def check_for_contradiction(self, response: str) -> list:
        """Check if response contradicts recorded decisions."""
        contradictions = []
        for decision in self.decisions:
            # Simple check: does response suggest opposite?
            # Production would use more sophisticated detection
            if self._might_contradict(response, decision):
                contradictions.append(decision)
        return contradictions

    def _might_contradict(self, response: str, decision: dict) -> bool:
        """Placeholder - implement based on your setup."""
        # In production, use NLP or embeddings to detect contradiction
        return False


# --- Section: Bounded Memory with Leak Prevention ---

class BoundedMemory:
    """Memory with hard limits to prevent leaks."""

    ABSOLUTE_MAX_TOKENS = 50000  # Never exceed this
    WARNING_THRESHOLD = 0.7  # Warn at 70%

    def __init__(self):
        self.messages = []
        self.logger = None  # Placeholder - implement based on your setup

    def add(self, role: str, content: str):
        """Add with limit enforcement."""
        self.messages.append({"role": role, "content": content})

        current = self.estimate_tokens()

        if current > self.ABSOLUTE_MAX_TOKENS:
            self._emergency_compress()
            if self.logger:
                self.logger.warning(f"Emergency compression triggered at {current} tokens")

        elif current > self.ABSOLUTE_MAX_TOKENS * self.WARNING_THRESHOLD:
            self._proactive_compress()
            if self.logger:
                self.logger.info(f"Proactive compression at {current} tokens")

    def estimate_tokens(self) -> int:
        """Estimate tokens in messages."""
        return sum(len(m["content"]) // 4 for m in self.messages)

    def _emergency_compress(self):
        """Aggressive compression when limits exceeded."""
        # Keep only essential: key facts + last 5 messages
        self.messages = self.messages[-5:]

    def _proactive_compress(self):
        """Gentle compression before limits hit."""
        # Standard tiered compression
        # Placeholder - implement based on your setup
        pass


# --- Section: Example Usage ---

if __name__ == "__main__":
    print("Chapter 5: Managing Conversation History - Code Examples\n")

    # Example 1: Sliding Window Memory
    print("=== Sliding Window Memory ===")
    sliding_memory = SlidingWindowMemory(max_messages=5)
    sliding_memory.add("user", "What is Python?")
    sliding_memory.add("assistant", "Python is a programming language...")
    sliding_memory.add("user", "How do I install it?")
    sliding_memory.add("assistant", "You can download it from python.org...")
    print(f"Messages stored: {len(sliding_memory.get_messages())}")
    print(f"Estimated tokens: {sliding_memory._estimate_tokens()}\n")

    # Example 2: Tiered Memory
    print("=== Tiered Memory ===")
    tiered_memory = TieredMemory(llm_client=None)
    for i in range(15):
        tiered_memory.add("user", f"Message {i}")
        tiered_memory.add("assistant", f"Response {i}")
    print(f"Active messages: {len(tiered_memory.active_messages)}")
    print(f"Summaries: {len(tiered_memory.summaries)}")
    print(f"Key facts: {len(tiered_memory.key_facts)}\n")

    # Example 3: Decision Tracker
    print("=== Decision Tracker ===")
    decisions = DecisionTracker()
    decisions.record_decision("database", "We will use PostgreSQL")
    decisions.record_decision("language", "We will use Python")
    print(decisions.get_decisions_context())

    print("\nAll code examples executed successfully!")
