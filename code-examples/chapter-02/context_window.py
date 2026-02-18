"""Chapter 2: The Context Window — Code Examples from Context Engineering book."""

from typing import Dict, List, Tuple
from datetime import datetime


# --- Section: Context Window Sizes and Tokens ---

class TokenizationBasics:
    """Understanding tokens as the unit of context."""

    @staticmethod
    def token_estimates() -> Dict[str, int]:
        """Rough token-to-text conversions for English.

        Rule of thumb: 1 token ≈ 4 characters or ≈ 0.75 words
        Code is less efficient than prose.
        """
        return {
            "hello": 1,  # 5 chars
            "understanding": 2,  # 13 chars, typically 2-3 tokens
            "context_engineering_is_fascinating": 5,  # ~6 tokens
        }

    @staticmethod
    def model_context_windows() -> Dict[str, Dict[str, str]]:
        """Current context window sizes as of early 2026."""
        return {
            "Claude 4.5 Sonnet": {
                "tokens": "200,000",
                "words": "~150,000",
                "pages": "~300"
            },
            "GPT-5": {
                "tokens": "400,000",
                "words": "~300,000",
                "pages": "~600"
            },
            "Gemini 3 Pro": {
                "tokens": "1,500,000",
                "words": "~1,000,000",
                "pages": "~2,000"
            }
        }

    @staticmethod
    def effective_vs_theoretical_capacity() -> Dict[str, str]:
        """The difference between advertised and usable window size."""
        return {
            "theoretical_maximum": "200,000 tokens",
            "recommended_maximum": "120,000-140,000 tokens (60-70%)",
            "reason": "Model performance degrades before hitting theoretical limit",
            "implication": "Design for ~70% capacity, not 100%"
        }


# --- Section: Context Analyzer ---

class ContextAnalyzer:
    """Analyze context window consumption by component."""

    def __init__(self, window_size: int = 200_000):
        """Initialize analyzer with window size."""
        self.window_size = window_size

    def analyze(self, system_prompt: str, messages: list,
                retrieved_docs: list, tools: list) -> dict:
        """Break down token usage by component.

        Args:
            system_prompt: System prompt text
            messages: List of messages with 'content' field
            retrieved_docs: List of document strings
            tools: List of tool definitions

        Returns:
            Dictionary with component breakdown and metrics
        """
        components = {
            "system_prompt": self._count_tokens(system_prompt),
            "conversation": sum(self._count_tokens(m["content"]) for m in messages),
            "retrieved_docs": sum(self._count_tokens(doc) for doc in retrieved_docs),
            "tools": sum(self._count_tokens(str(tool)) for tool in tools),
        }

        total = sum(components.values())
        remaining = self.window_size - total

        return {
            "components": components,
            "total_used": total,
            "remaining": remaining,
            "usage_percent": (total / self.window_size) * 100,
            "warning": total > self.window_size * 0.7
        }

    def _count_tokens(self, text: str) -> int:
        """Estimate token count.

        Uses anthropic's token counting if available, otherwise falls back
        to the ~4 characters per token heuristic.

        For production, always use the actual tokenizer:
            pip install anthropic
            client = anthropic.Anthropic()
            count = client.count_tokens(text)
        """
        try:
            import anthropic
            client = anthropic.Anthropic()
            return client.count_tokens(text)
        except (ImportError, Exception):
            # Fallback: rough estimate (1 token ≈ 4 characters)
            return len(text) // 4


# --- Section: Typical Production Allocation ---

class TypicalProductionAllocation:
    """How a real production system allocates its context window."""

    @staticmethod
    def customer_support_agent() -> Dict[str, Dict]:
        """Allocation for a customer support agent (200K window)."""
        return {
            "system_prompt": {
                "tokens": 4_000,
                "percent": 2,
                "purpose": "Role, rules, output format"
            },
            "conversation_history": {
                "tokens": 60_000,
                "percent": 30,
                "purpose": "Recent exchanges (last 15-20 turns)"
            },
            "retrieved_documents": {
                "tokens": 50_000,
                "percent": 25,
                "purpose": "Knowledge base results"
            },
            "tool_definitions": {
                "tokens": 6_000,
                "percent": 3,
                "purpose": "Available actions"
            },
            "examples": {
                "tokens": 10_000,
                "percent": 5,
                "purpose": "Few-shot demonstrations"
            },
            "current_query": {
                "tokens": 2_000,
                "percent": 1,
                "purpose": "User's actual question"
            },
            "buffer": {
                "tokens": 68_000,
                "percent": 34,
                "purpose": "Room for response + safety margin"
            }
        }

    @staticmethod
    def component_scaling_patterns() -> Dict[str, str]:
        """How components scale differently as systems grow."""
        return {
            "system_prompts": "Stable - fixed cost regardless of scale",
            "conversation_history": "Grows linearly with conversation length",
            "retrieved_documents": "Scales with query complexity",
            "tool_definitions": "Scales with capability/number of tools"
        }


# --- Section: Lost in the Middle Problem ---

class LostInTheMiddle:
    """The position effect phenomenon in context windows."""

    @staticmethod
    def accuracy_by_position() -> Dict[str, int]:
        """Information accuracy depends on position in context."""
        return {
            "beginning_10_20_percent": 80,  # ~80% accuracy
            "end_10_20_percent": 75,        # ~75% accuracy
            "middle_40_60_percent": 30      # ~20-40% accuracy
        }

    @staticmethod
    def why_it_happens() -> str:
        """Technical explanation of position effects."""
        return """The transformer architecture powers modern LLMs with attention
        mechanisms that allocate more focus to:

        1. BEGINNING: Where models expect introductions and key information
        2. END: Where conclusions and questions typically appear
        3. MIDDLE: A "dead zone" with less attention

        This pattern emerges from training data where important information
        clusters at these positions."""

    @staticmethod
    def primacy_and_recency_effects() -> Dict[str, str]:
        """Two specific attention effects."""
        return {
            "primacy_effect": "Information at beginning gets more attention",
            "recency_effect": "Information at end also gets elevated attention",
            "middle_zone": "Gets least attention (most likely to be overlooked)"
        }

    @staticmethod
    def optimal_context_structure() -> str:
        """How to structure context to maximize attention."""
        return """
[BEGINNING - High attention]
System prompt with critical rules
Most important context
Key facts that must be used

[MIDDLE - Lower attention]
Conversation history
Retrieved documents
Supporting examples
Background information

[END - High attention]
Re-statement of key constraints
The actual question/task
Output format requirements
"""


# --- Section: Testing Position Effects ---

def test_position_effect(ai, fact: str, query: str, filler_text: str) -> dict:
    """Test how fact position affects model's use of that fact.

    Args:
        ai: AI assistant instance with ask() method
        fact: The fact to test placement of
        query: The question to ask
        filler_text: Neutral text to pad context

    Returns:
        Dictionary showing whether fact was used at each position

    Typical results: {"beginning": True, "middle": False, "end": True}
    """
    results = {}

    # Fact at beginning
    context_start = f"{fact}\n\n{filler_text}\n\nQuestion: {query}"
    results["beginning"] = check_fact_used(ai.ask(context_start), fact)

    # Fact in middle
    half = len(filler_text) // 2
    context_middle = f"{filler_text[:half]}\n\n{fact}\n\n{filler_text[half:]}\n\nQuestion: {query}"
    results["middle"] = check_fact_used(ai.ask(context_middle), fact)

    # Fact at end (just before question)
    context_end = f"{filler_text}\n\n{fact}\n\nQuestion: {query}"
    results["end"] = check_fact_used(ai.ask(context_end), fact)

    return results


def check_fact_used(response: str, fact: str) -> bool:
    """Check if fact appears to be used in response.

    Placeholder - implement based on your fact verification strategy.
    """
    return fact.lower() in response.lower()


# --- Section: Context Rot ---

class ContextRot:
    """When more context makes AI perform worse."""

    @staticmethod
    def symptoms() -> List[str]:
        """Warning signs of context rot."""
        return [
            "Declining accuracy as context grows",
            "Increased hallucination (inventing information)",
            "Instruction forgetting (ignoring system prompt rules)",
            "Coherence breakdown in responses",
            "Slower response times"
        ]

    @staticmethod
    def why_it_happens() -> str:
        """The technical reason for context rot."""
        return """Transformers create n² attention relationships between tokens.

        At 1,000 tokens: 1 million relationships
        At 10,000 tokens: 100 million relationships
        At 100,000 tokens: 10 billion relationships

        As context grows:
        - Attention dilutes across more tokens
        - Signal degrades under noise
        - Computation strain increases
        - Quality per token decreases
        """

    @staticmethod
    def inflection_point() -> Dict[str, str]:
        """Where performance starts degrading."""
        return {
            "typical_threshold": "60,000-80,000 tokens for retrieval tasks",
            "varies_by": "Model and task type",
            "practical_rule": "70% of window = time to intervene",
            "for_200k_window": "140K tokens = warning, 160K = danger zone"
        }

    @staticmethod
    def performance_degradation_curve() -> str:
        """Visual representation of context rot."""
        return """
Quality
  │
  │██████████████████████████████
  │                              ████████
  │                                      ██████
  │                                           ████
  │                                              ███
  │                                                ██
  └─────────────────────────────────────────────────── Tokens
  0      32K      64K      100K     150K     200K
                         ↑
                   Inflection point
                   (varies by model/task)
        """


# --- Section: Measuring Context Rot ---

def measure_context_rot(ai, test_cases: list, context_sizes: list) -> list:
    """Measure how performance degrades with increasing context.

    Args:
        ai: AI assistant instance
        test_cases: List of (question, expected_answer) tuples
        context_sizes: List of token sizes to test [10K, 25K, 50K, ...]

    Returns:
        List of results showing accuracy at each size
    """
    results = []

    for size in context_sizes:
        # Generate filler context to reach target size
        filler = generate_filler(target_tokens=size)

        correct = 0
        for question, expected_answer in test_cases:
            full_context = filler + f"\n\nQuestion: {question}"
            response = ai.ask(full_context)
            if verify_answer(response, expected_answer):
                correct += 1

        accuracy = correct / len(test_cases)
        degradation = results[0]["accuracy"] - accuracy if results else 0

        results.append({
            "context_size": size,
            "accuracy": accuracy,
            "degradation": degradation
        })

    return results


def generate_filler(target_tokens: int) -> str:
    """Generate filler text to reach a target token count.

    Creates realistic-looking context padding using varied paragraph structures.
    This simulates real conversation history or retrieved documents that
    dilute the model's attention budget.
    """
    # Each paragraph is ~50 tokens. We generate enough to hit our target.
    paragraphs = [
        "The system processes incoming requests through a series of validation steps. "
        "Each request is checked for proper authentication, rate limiting compliance, "
        "and input format before being forwarded to the appropriate handler.",
        "Error handling follows a cascading pattern where each layer catches specific "
        "exception types and either recovers gracefully or propagates with added context. "
        "The outermost handler logs the full stack trace for debugging purposes.",
        "Configuration management uses environment variables with sensible defaults. "
        "All settings can be overridden at runtime through the admin dashboard, "
        "which applies changes without requiring a service restart.",
        "The caching layer sits between the application and the database, storing "
        "frequently accessed records with a configurable TTL. Cache invalidation "
        "is triggered by write operations on the corresponding database tables.",
        "Monitoring endpoints expose health checks, readiness probes, and detailed "
        "metrics in Prometheus format. Alerting rules trigger when error rates exceed "
        "the configured threshold for more than five consecutive minutes.",
    ]
    tokens_per_paragraph = 50  # approximate
    repetitions = max(1, target_tokens // (tokens_per_paragraph * len(paragraphs)))
    filler_parts = []
    for i in range(repetitions):
        for p in paragraphs:
            filler_parts.append(p)
            if len(" ".join(filler_parts)) // 4 >= target_tokens:
                return " ".join(filler_parts)
    return " ".join(filler_parts)


def verify_answer(response: str, expected_answer: str) -> bool:
    """Verify if response matches expected answer.

    Uses a multi-strategy approach:
    1. Exact substring match (case-insensitive)
    2. Key phrase overlap — checks if the important words from the expected
       answer appear in the response

    For production evaluation, consider LLM-as-Judge (Chapter 12) or
    embedding-based similarity scoring.
    """
    response_lower = response.lower()
    expected_lower = expected_answer.lower()

    # Strategy 1: Direct substring match
    if expected_lower in response_lower:
        return True

    # Strategy 2: Key phrase overlap
    # Extract meaningful words (>3 chars) from expected answer
    stop_words = {"the", "and", "for", "that", "this", "with", "from", "have", "been"}
    expected_words = {
        w for w in expected_lower.split()
        if len(w) > 3 and w not in stop_words
    }
    if not expected_words:
        return False

    matches = sum(1 for w in expected_words if w in response_lower)
    overlap_ratio = matches / len(expected_words)

    # Consider it correct if 70%+ of key phrases appear
    return overlap_ratio >= 0.7


# --- Section: Context-Aware CodebaseAI ---

class ContextAwareCodebaseAI:
    """CodebaseAI with context window management (v0.2)."""

    WINDOW_SIZE = 200_000
    WARNING_THRESHOLD = 0.7  # Warn at 70%

    def __init__(self, config=None):
        """Initialize CodebaseAI with context awareness."""
        self.config = config or {}
        # Placeholder - implement based on your setup
        self.client = None
        self.system_prompt = "You are a helpful coding assistant."

    def ask(self, question: str, code: str = None,
            conversation_history: list = None) -> dict:
        """Ask a question with context awareness.

        Args:
            question: The user's question
            code: Optional code to analyze
            conversation_history: Optional previous messages

        Returns:
            Response with context usage information
        """
        # Analyze context before sending
        context_check = self._check_context(
            question, code, conversation_history or []
        )

        if context_check["warning"]:
            print(f"⚠️  Context at {context_check['usage_percent']:.1f}% capacity")
            print(f"   Consider: {context_check['recommendation']}")

        # Build and send the request (placeholder)
        # response = self.client.messages.create(...)

        return {
            "content": "response would go here",
            "context_usage": context_check
        }

    def _check_context(self, question: str, code: str, history: list) -> dict:
        """Analyze context consumption and provide warnings."""
        components = {
            "system_prompt": self._count_tokens(self.system_prompt),
            "conversation": sum(self._count_tokens(m.get("content", "")) for m in history),
            "code": self._count_tokens(code or ""),
            "question": self._count_tokens(question),
        }

        total = sum(components.values())
        usage_pct = total / self.WINDOW_SIZE

        # Generate specific recommendations
        recommendation = None
        if usage_pct > self.WARNING_THRESHOLD:
            if components["conversation"] > total * 0.4:
                recommendation = "Conversation history is large. Consider summarizing older exchanges."
            elif components["code"] > total * 0.5:
                recommendation = "Code context is large. Consider focusing on relevant sections."

        return {
            "components": components,
            "total_tokens": total,
            "usage_percent": usage_pct * 100,
            "warning": usage_pct > self.WARNING_THRESHOLD,
            "recommendation": recommendation
        }

    def _count_tokens(self, text: str) -> int:
        """Count tokens, falling back to estimate if tokenizer unavailable."""
        if not text:
            return 0
        try:
            import anthropic
            client = anthropic.Anthropic()
            return client.count_tokens(text)
        except (ImportError, Exception):
            return len(text) // 4


# --- Section: Debugging Context Issues ---

class ContextWindowDebugging:
    """Systematic approach to debugging context-related issues."""

    @staticmethod
    def why_did_ai_forget() -> List[str]:
        """Systematic debugging steps for "AI forgot" issues."""
        return [
            "Step 1: Check what's actually in the context",
            "Step 2: Check token consumption (are we near limit?)",
            "Step 3: Check position (is critical info in middle?)",
            "Step 4: Test with reduced context",
            "Step 5: Test with explicit repetition"
        ]

    @staticmethod
    def debugging_checklist() -> Dict[str, str]:
        """Diagnostic questions to ask."""
        return {
            "is_info_present": "Is the information actually in context?",
            "token_consumption": "Are we at 80%+ of window?",
            "position": "Is critical info buried in middle?",
            "context_rot": "Does reducing context improve accuracy?",
            "repetition": "Does repeating info near end help?"
        }


# --- Section: Engineering Principles ---

class ConstraintsShapeDesign:
    """How context constraints should drive architecture."""

    @staticmethod
    def design_decisions() -> Dict[str, str]:
        """Let constraints drive your design."""
        return {
            "long_conversations": "Implement summarization, sliding windows, or multi-session",
            "many_documents": "Implement aggressive ranking, compression, multi-stage retrieval",
            "critical_instructions": "Position strategically, repeat, verify compliance",
            "general_approach": "Embrace constraints, don't fight them"
        }


class ResourceManagementMindset:
    """Treat context like any computational resource."""

    @staticmethod
    def management_practices() -> Dict[str, str]:
        """Resource management for context windows."""
        return {
            "budget_allocation": "Plan token usage per component, set limits",
            "monitoring": "Track consumption in production, alert on thresholds",
            "graceful_degradation": "Define behavior when exceeding budget",
            "optimization": "Regularly review and improve allocation efficiency"
        }


class ContextTradeoffs:
    """Every context decision involves trade-offs."""

    @staticmethod
    def allocation_tradeoffs() -> Dict[str, str]:
        """Common trade-offs in context allocation."""
        return {
            "conversation_vs_documents": "Memory vs. knowledge",
            "documents_vs_buffer": "Knowledge vs. response thoroughness",
            "system_prompt_vs_content": "Control vs. capacity",
            "tools_vs_content": "Capability vs. available context",
            "examples_vs_live_context": "Guidance vs. flexibility"
        }


if __name__ == "__main__":
    print("=" * 70)
    print("Chapter 2: The Context Window")
    print("=" * 70)

    # --- Token Estimates ---
    print("\n1. Token Conversion Examples:")
    print("-" * 70)
    print("   'Hello' = 1 token")
    print("   'Understanding' = 2-3 tokens")
    print("   'Context engineering is fascinating' = ~5 tokens")
    print("   Rule: 1 token ≈ 4 characters or 0.75 words")

    # --- Model Context Sizes ---
    print("\n2. Current Model Context Windows (early 2026):")
    print("-" * 70)
    windows = TokenizationBasics.model_context_windows()
    for model, sizes in windows.items():
        print(f"   {model}:")
        print(f"     - {sizes['tokens']} tokens")
        print(f"     - ~{sizes['words']} words")
        print(f"     - ~{sizes['pages']} pages")

    # --- Context Analyzer Example ---
    print("\n3. Context Analysis Example:")
    print("-" * 70)
    analyzer = ContextAnalyzer(window_size=200_000)
    sample_analysis = analyzer.analyze(
        system_prompt="You are a helpful assistant",
        messages=[{"content": "Hello"}, {"content": "Response"}],
        retrieved_docs=["Document 1", "Document 2"],
        tools=[{"name": "search"}]
    )
    print(f"   Total tokens used: {sample_analysis['total_used']:,}")
    print(f"   Usage: {sample_analysis['usage_percent']:.1f}%")
    print(f"   Within 70% threshold: {not sample_analysis['warning']}")

    # --- Position Effects ---
    print("\n4. Lost in the Middle Position Effects:")
    print("-" * 70)
    position_data = LostInTheMiddle.accuracy_by_position()
    print(f"   Beginning (0-20%): {position_data['beginning_10_20_percent']}% accuracy")
    print(f"   End (80-100%): {position_data['end_10_20_percent']}% accuracy")
    print(f"   Middle (40-60%): {position_data['middle_40_60_percent']}% accuracy")

    # --- Context Rot ---
    print("\n5. Context Rot Warning Signs:")
    print("-" * 70)
    symptoms = ContextRot.symptoms()
    for symptom in symptoms:
        print(f"   • {symptom}")

    # --- 70% Rule ---
    print("\n6. The 70% Rule for 200K Context Window:")
    print("-" * 70)
    print("   0 - 140,000 tokens: Normal operation")
    print("   140,000 - 160,000 tokens: Warning zone")
    print("   160,000+ tokens: Danger zone")

    # --- Trade-offs ---
    print("\n7. Context Allocation Trade-offs:")
    print("-" * 70)
    tradeoffs = ContextTradeoffs.allocation_tradeoffs()
    for choice, tradeoff in tradeoffs.items():
        print(f"   • {choice}: {tradeoff}")

    print("\n" + "=" * 70)
    print("Key Insight: Effective context capacity is 60-70% of theoretical")
    print("maximum. Position matters. Context rot is real and measurable.")
    print("=" * 70)
