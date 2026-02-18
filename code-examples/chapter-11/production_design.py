"""
Chapter 11: Designing for Production — Code Examples from Context Engineering book.

This module contains production-ready patterns for deploying AI systems at scale,
including context budgeting, caching, rate limiting, cost tracking, graceful degradation,
context validation, circuit breakers, quality monitoring, prompt versioning, A/B testing,
and operational dashboards.

Run with: python production_design.py
"""

import hashlib
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional, Dict, Any, List

logger = logging.getLogger(__name__)


# =============================================================================
# Section 1: Context Budget Calculation
# =============================================================================

def estimate_tokens(content) -> int:
    """Estimate token count for content (rough approximation: ~1.3 tokens/word)."""
    if isinstance(content, str):
        return int(len(content.split()) * 1.3)
    if isinstance(content, list):
        return sum(estimate_tokens(item) for item in content)
    return 0


def truncate_to_tokens(content: str, limit: int) -> str:
    """Truncate content to approximate token limit."""
    words = content.split()
    word_limit = int(limit / 1.3)
    return " ".join(words[:word_limit])


@dataclass
class ContextBudget:
    """Define token budgets for each context component."""
    system_prompt: int = 500
    user_query: int = 1000
    memory: int = 400
    rag: int = 2000
    conversation: int = 2000
    total_limit: int = 16000

    def allocate(self, components: dict) -> dict:
        """Allocate tokens to components within budget."""
        allocated = {}

        for name, content in components.items():
            limit = getattr(self, name, 1000)
            tokens = estimate_tokens(content)

            if tokens <= limit:
                allocated[name] = content
            else:
                allocated[name] = truncate_to_tokens(content, limit)

        return allocated

    def remaining(self, allocated: dict) -> int:
        """Calculate remaining token budget after allocation."""
        used = sum(estimate_tokens(v) for v in allocated.values())
        return max(0, self.total_limit - used)


class ContextBudgetCalculator:
    """Calculate context costs for production planning."""

    def __init__(self, input_price_per_million: float, output_price_per_million: float):
        self.input_price = input_price_per_million
        self.output_price = output_price_per_million

    def estimate_query_cost(
        self,
        system_prompt_tokens: int,
        memory_tokens: int,
        rag_tokens: int,
        conversation_tokens: int,
        query_tokens: int,
        expected_output_tokens: int
    ) -> dict:
        """Estimate cost for a single query."""
        total_input = (system_prompt_tokens + memory_tokens +
                      rag_tokens + conversation_tokens + query_tokens)

        input_cost = (total_input / 1_000_000) * self.input_price
        output_cost = (expected_output_tokens / 1_000_000) * self.output_price

        return {
            "total_input_tokens": total_input,
            "output_tokens": expected_output_tokens,
            "input_cost": round(input_cost, 6),
            "output_cost": round(output_cost, 6),
            "total_cost": round(input_cost + output_cost, 6),
        }

    def project_monthly(self, queries_per_day: int, avg_cost: float) -> float:
        """Project monthly costs from daily usage."""
        return round(queries_per_day * 30 * avg_cost, 2)


# =============================================================================
# Section 2: Context Caching
# =============================================================================

class ContextCache:
    """Production cache with TTL and event-based invalidation."""

    def __init__(self, default_ttl: int = 3600):
        self.cache: Dict[str, tuple] = {}
        self.default_ttl = default_ttl
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[str]:
        """Get cached context if fresh."""
        if key not in self.cache:
            self.misses += 1
            return None
        value, expiry = self.cache[key]
        if time.time() > expiry:
            del self.cache[key]
            self.misses += 1
            return None
        self.hits += 1
        return value

    def put(self, key: str, value: str, ttl: int = None):
        """Store context with expiration."""
        ttl = ttl or self.default_ttl
        self.cache[key] = (value, time.time() + ttl)

    def invalidate(self, pattern: str):
        """Invalidate all keys matching pattern (event-driven)."""
        to_remove = [k for k in self.cache if pattern in k]
        for k in to_remove:
            del self.cache[k]
        return len(to_remove)

    def stats(self) -> dict:
        """Cache performance metrics."""
        now = time.time()
        active = sum(1 for _, (_, exp) in self.cache.items() if now <= exp)
        total_requests = self.hits + self.misses
        hit_rate = self.hits / total_requests if total_requests > 0 else 0.0
        return {
            "total_entries": len(self.cache),
            "active": active,
            "hit_rate": round(hit_rate, 3),
            "total_hits": self.hits,
            "total_misses": self.misses,
        }


class SemanticCache:
    """Cache responses for semantically similar queries.

    Uses simple string similarity as a stand-in for embedding-based similarity.
    In production, replace _similarity() with cosine similarity on embeddings.
    """

    def __init__(self, similarity_threshold: float = 0.92, ttl_seconds: int = 3600):
        self.entries: List[dict] = []
        self.threshold = similarity_threshold
        self.ttl = ttl_seconds
        self.hits = 0
        self.misses = 0

    def get(self, query: str, context_hash: str) -> Optional[str]:
        """Find cached response for similar query with same context."""
        now = time.time()
        query_lower = query.lower().strip()

        for entry in self.entries:
            # Must match context (same codebase state)
            if entry["context_hash"] != context_hash:
                continue
            # Must not be expired
            if now - entry["timestamp"] > self.ttl:
                continue
            # Must be semantically similar
            similarity = self._similarity(query_lower, entry["query"])
            if similarity >= self.threshold:
                self.hits += 1
                return entry["response"]

        self.misses += 1
        return None

    def put(self, query: str, context_hash: str, response: str):
        """Store response for future similar queries."""
        self.entries.append({
            "query": query.lower().strip(),
            "context_hash": context_hash,
            "response": response,
            "timestamp": time.time(),
        })

    def _similarity(self, a: str, b: str) -> float:
        """Simple word-overlap similarity (replace with embedding cosine in production)."""
        words_a = set(a.split())
        words_b = set(b.split())
        if not words_a or not words_b:
            return 0.0
        intersection = words_a & words_b
        union = words_a | words_b
        return len(intersection) / len(union)

    def stats(self) -> dict:
        """Semantic cache statistics."""
        total = self.hits + self.misses
        return {
            "entries": len(self.entries),
            "hit_rate": round(self.hits / total, 3) if total > 0 else 0.0,
            "hits": self.hits,
            "misses": self.misses,
        }


# =============================================================================
# Section 3: Rate Limiting
# =============================================================================

@dataclass
class RateLimitResult:
    """Result of rate limit check."""
    allowed: bool
    reason: str = ""
    retry_after_seconds: int = 0
    limit: int = 0
    used: int = 0
    remaining_minute: int = 0
    remaining_day: int = 0


class RateLimitStorage:
    """Base class for rate limit storage."""
    def get(self, key: str, default: int = 0) -> int:
        raise NotImplementedError

    def increment(self, key: str, amount: int, ttl_seconds: int = 60) -> None:
        raise NotImplementedError


class InMemoryRateLimitStorage(RateLimitStorage):
    """In-memory implementation of rate limit storage."""
    def __init__(self):
        self._storage: Dict[str, tuple] = {}

    def get(self, key: str, default: int = 0) -> int:
        if key not in self._storage:
            return default
        value, expiry = self._storage[key]
        if time.time() > expiry:
            del self._storage[key]
            return default
        return value

    def increment(self, key: str, amount: int, ttl_seconds: int = 60) -> None:
        current = self.get(key, 0)
        self._storage[key] = (current + amount, time.time() + ttl_seconds)


class TokenRateLimiter:
    """Rate limit by tokens consumed, not just request count."""

    def __init__(
        self,
        tokens_per_minute: int,
        tokens_per_day: int,
        storage: RateLimitStorage
    ):
        self.minute_limit = tokens_per_minute
        self.day_limit = tokens_per_day
        self.storage = storage

    def check_and_consume(self, user_id: str, tokens: int) -> RateLimitResult:
        """Check limits and consume tokens if allowed."""
        minute_key = f"{user_id}:minute:{self._current_minute()}"
        day_key = f"{user_id}:day:{self._current_day()}"

        minute_used = self.storage.get(minute_key, default=0)
        day_used = self.storage.get(day_key, default=0)

        # Check minute limit
        if minute_used + tokens > self.minute_limit:
            return RateLimitResult(
                allowed=False,
                reason="minute_limit_exceeded",
                retry_after_seconds=60 - self._seconds_into_minute(),
                limit=self.minute_limit,
                used=minute_used
            )

        # Check daily limit
        if day_used + tokens > self.day_limit:
            return RateLimitResult(
                allowed=False,
                reason="daily_limit_exceeded",
                retry_after_seconds=self._seconds_until_midnight(),
                limit=self.day_limit,
                used=day_used
            )

        # Consume tokens
        self.storage.increment(minute_key, tokens, ttl_seconds=60)
        self.storage.increment(day_key, tokens, ttl_seconds=86400)

        return RateLimitResult(
            allowed=True,
            remaining_minute=self.minute_limit - minute_used - tokens,
            remaining_day=self.day_limit - day_used - tokens
        )

    @staticmethod
    def _current_minute() -> str:
        """Get current minute for bucketing."""
        return datetime.utcnow().strftime("%Y-%m-%d %H:%M")

    @staticmethod
    def _current_day() -> str:
        """Get current day for bucketing."""
        return datetime.utcnow().strftime("%Y-%m-%d")

    @staticmethod
    def _seconds_into_minute() -> int:
        """Seconds elapsed in current minute."""
        now = datetime.utcnow()
        return now.second

    @staticmethod
    def _seconds_until_midnight() -> int:
        """Seconds remaining until midnight UTC.

        Uses timedelta for correct calculation (not .seconds which
        only returns the seconds component of the timedelta).
        """
        now = datetime.utcnow()
        midnight = now.replace(
            hour=0, minute=0, second=0, microsecond=0
        ) + timedelta(days=1)
        return int((midnight - now).total_seconds())


# Tiered rate limits
RATE_LIMIT_TIERS = {
    "free": {
        "tokens_per_minute": 10_000,
        "tokens_per_day": 100_000,
        "max_context_size": 8_000,
        "models_allowed": ["budget"],
    },
    "pro": {
        "tokens_per_minute": 50_000,
        "tokens_per_day": 500_000,
        "max_context_size": 32_000,
        "models_allowed": ["budget", "standard"],
    },
    "enterprise": {
        "tokens_per_minute": 200_000,
        "tokens_per_day": 5_000_000,
        "max_context_size": 128_000,
        "models_allowed": ["budget", "standard", "premium"],
    }
}


@dataclass
class RateLimitHeaders:
    """Information to include in API responses."""
    limit_minute: int
    remaining_minute: int
    limit_day: int
    remaining_day: int
    reset_minute: int  # Unix timestamp
    reset_day: int     # Unix timestamp

    def to_headers(self) -> Dict[str, str]:
        return {
            "X-RateLimit-Limit-Minute": str(self.limit_minute),
            "X-RateLimit-Remaining-Minute": str(self.remaining_minute),
            "X-RateLimit-Limit-Day": str(self.limit_day),
            "X-RateLimit-Remaining-Day": str(self.remaining_day),
            "X-RateLimit-Reset-Minute": str(self.reset_minute),
            "X-RateLimit-Reset-Day": str(self.reset_day),
        }


# =============================================================================
# Section 4: Circuit Breaker
# =============================================================================

class ContextCircuitBreaker:
    """Circuit breaker for context retrieval services.

    Three states:
    - closed: requests flow normally
    - open: requests fail fast (use fallback)
    - half_open: testing if service has recovered
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: int = 30,
        half_open_max_calls: int = 3,
        name: str = "default"
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        self.name = name

        self.state = "closed"
        self.failure_count = 0
        self.last_failure_time = 0.0
        self.half_open_successes = 0
        self.total_opens = 0

    def allow_request(self) -> bool:
        """Should we attempt the real service?"""
        if self.state == "closed":
            return True

        if self.state == "open":
            if time.time() - self.last_failure_time > self.recovery_timeout:
                self.state = "half_open"
                self.half_open_successes = 0
                logger.info(f"Circuit '{self.name}' entering half_open state")
                return True
            return False

        if self.state == "half_open":
            return True

        return False

    def record_success(self):
        """Record successful call."""
        if self.state == "half_open":
            self.half_open_successes += 1
            if self.half_open_successes >= self.half_open_max_calls:
                self.state = "closed"
                self.failure_count = 0
                logger.info(f"Circuit '{self.name}' closed (recovered)")
        elif self.state == "closed":
            self.failure_count = 0

    def record_failure(self):
        """Record failed call."""
        self.failure_count += 1
        self.last_failure_time = time.time()

        if self.state == "half_open":
            self.state = "open"
            self.total_opens += 1
            logger.warning(f"Circuit '{self.name}' reopened (half_open test failed)")
        elif self.failure_count >= self.failure_threshold:
            self.state = "open"
            self.total_opens += 1
            logger.warning(
                f"Circuit '{self.name}' opened after {self.failure_count} failures"
            )

    def status(self) -> dict:
        """Get circuit breaker status."""
        return {
            "name": self.name,
            "state": self.state,
            "failure_count": self.failure_count,
            "total_opens": self.total_opens,
        }


# =============================================================================
# Section 5: Graceful Degradation
# =============================================================================

@dataclass
class ContextResult:
    """Result of context building."""
    components: dict
    degraded: bool = False
    degradation_level: str = "normal"
    total_tokens: int = 0
    retrieved_count: int = 0
    relevant_count: int = 0
    referenced_tokens: int = 0
    avg_age: float = 0.0


class GracefulContextBuilder:
    """Build context with graceful degradation under constraints.

    Priority order: what to cut first when constrained:
    1. conversation_history (oldest context)
    2. rag_results (reduce retrieval)
    3. memory (reduce personalization)
    Never cut: system_prompt, user_query
    """

    DEGRADATION_ORDER = [
        "conversation_history",
        "rag_results",
        "memory",
    ]

    def __init__(
        self,
        system_prompt: str = "You are a helpful coding assistant.",
        memory_store=None,
        rag_pipeline=None,
        history_store=None
    ):
        self.system_prompt = system_prompt
        self.memory_store = memory_store
        self.rag_pipeline = rag_pipeline
        self.history_store = history_store

    def build(
        self,
        query: str,
        budget: ContextBudget,
        constraint_level: str = "normal",
        memory_items: Optional[List[str]] = None,
        rag_results: Optional[List[str]] = None,
        conversation_history: Optional[List[str]] = None,
    ) -> ContextResult:
        """Build context, applying degradation if constrained.

        Args:
            query: The user's question
            budget: Token budget constraints
            constraint_level: "normal", "tight", or "minimal"
            memory_items: Pre-retrieved memory items (or None to use store)
            rag_results: Pre-retrieved RAG chunks (or None to use pipeline)
            conversation_history: Pre-loaded history (or None to use store)
        """
        # Get raw context from stores or use provided values
        raw_memory = memory_items or self._get_memory(query)
        raw_rag = rag_results or self._get_rag(query)
        raw_history = conversation_history or self._get_history()

        # Apply constraint-based degradation
        if constraint_level == "tight":
            raw_memory = raw_memory[:2] if isinstance(raw_memory, list) else raw_memory[:200]
            raw_rag = raw_rag[:3] if isinstance(raw_rag, list) else raw_rag[:500]
            raw_history = raw_history[:3] if isinstance(raw_history, list) else raw_history[:300]

        elif constraint_level == "minimal":
            raw_memory = []
            raw_rag = raw_rag[:1] if isinstance(raw_rag, list) else raw_rag[:200]
            raw_history = []

        # Convert lists to strings for budgeting
        memory_str = "\n".join(raw_memory) if isinstance(raw_memory, list) else str(raw_memory)
        rag_str = "\n".join(raw_rag) if isinstance(raw_rag, list) else str(raw_rag)
        history_str = "\n".join(raw_history) if isinstance(raw_history, list) else str(raw_history)

        components = {
            "system_prompt": self.system_prompt,
            "user_query": query,
            "memory": memory_str,
            "rag": rag_str,
            "conversation": history_str,
        }

        # Apply token budgets
        allocated = budget.allocate(components)
        total_tokens = sum(estimate_tokens(v) for v in allocated.values())

        return ContextResult(
            components=allocated,
            degraded=constraint_level != "normal",
            degradation_level=constraint_level,
            total_tokens=total_tokens,
            retrieved_count=len(raw_rag) if isinstance(raw_rag, list) else 1,
            relevant_count=len(raw_rag) if isinstance(raw_rag, list) else 1,
        )

    def _get_memory(self, query: str) -> List[str]:
        """Retrieve memory items. Returns empty list if store unavailable."""
        if self.memory_store is None:
            return []
        try:
            return self.memory_store.retrieve(query, limit=5)
        except Exception:
            return []

    def _get_rag(self, query: str) -> List[str]:
        """Retrieve RAG results. Returns empty list if pipeline unavailable."""
        if self.rag_pipeline is None:
            return []
        try:
            return self.rag_pipeline.search(query, top_k=10)
        except Exception:
            return []

    def _get_history(self) -> List[str]:
        """Get conversation history. Returns empty list if store unavailable."""
        if self.history_store is None:
            return []
        try:
            return self.history_store.recent(limit=10)
        except Exception:
            return []


@dataclass
class ModelConfig:
    """Configuration for a model in fallback chain."""
    name: str
    timeout: int
    tier: str


@dataclass
class ModelResult:
    """Result of model execution."""
    response: str
    model_used: str
    fallback_used: bool


class ModelFallbackChain:
    """Try models in order until one succeeds."""

    def __init__(self, chain: Optional[List[ModelConfig]] = None):
        self.chain = chain or [
            ModelConfig("claude-3-5-sonnet", timeout=30, tier="premium"),
            ModelConfig("gpt-4o-mini", timeout=15, tier="budget"),
            ModelConfig("claude-3-haiku", timeout=10, tier="fast"),
        ]

    def execute(self, context: str, preferred_tier: str = "premium") -> ModelResult:
        """Execute query with automatic fallback (synchronous version)."""
        start_idx = next(
            (i for i, m in enumerate(self.chain) if m.tier == preferred_tier),
            0
        )

        errors = []
        for model in self.chain[start_idx:]:
            try:
                # Simulated execution (replace with actual API call)
                response = f"[Response from {model.name}] Analysis of: {context[:100]}..."
                return ModelResult(
                    response=response,
                    model_used=model.name,
                    fallback_used=model.tier != preferred_tier
                )
            except Exception as e:
                errors.append(f"{model.name}: {str(e)}")
                continue

        raise RuntimeError(f"All models failed: {errors}")


# Response mode selection
RESPONSE_MODES = {
    "full": {
        "instructions": "Provide a detailed explanation with code examples.",
        "max_tokens": 2000,
        "include_examples": True,
    },
    "standard": {
        "instructions": "Provide a clear explanation with one code example.",
        "max_tokens": 1000,
        "include_examples": True,
    },
    "concise": {
        "instructions": "Provide a brief, direct answer.",
        "max_tokens": 300,
        "include_examples": False,
    }
}


def select_response_mode(
    remaining_budget: int,
    latency_target: float,
    current_latency: float
) -> str:
    """Select response mode based on constraints."""
    if remaining_budget < 1000 or current_latency > latency_target * 0.8:
        return "concise"
    elif remaining_budget < 5000:
        return "standard"
    return "full"


# =============================================================================
# Section 6: Context Quality Monitoring
# =============================================================================

class ContextQualityMonitor:
    """Track context quality metrics in production."""

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.metrics = {
            "relevance_scores": [],
            "utilization_scores": [],
            "groundedness_scores": [],
            "freshness_ages": [],
        }

    def record_query(
        self,
        retrieved_chunks: int,
        relevant_chunks: int,
        context_tokens: int,
        referenced_tokens: int,
        response_grounded: bool,
        context_age_seconds: float
    ):
        """Record context quality for a single query."""
        self.metrics["relevance_scores"].append(
            relevant_chunks / max(retrieved_chunks, 1)
        )
        self.metrics["utilization_scores"].append(
            referenced_tokens / max(context_tokens, 1)
        )
        self.metrics["groundedness_scores"].append(1.0 if response_grounded else 0.0)
        self.metrics["freshness_ages"].append(context_age_seconds)

    def get_summary(self) -> dict:
        """Summarize context quality over recent window."""
        def avg(lst):
            recent = lst[-self.window_size:]
            return sum(recent) / max(len(recent), 1)

        return {
            "avg_relevance": round(avg(self.metrics["relevance_scores"]), 3),
            "avg_utilization": round(avg(self.metrics["utilization_scores"]), 3),
            "groundedness_rate": round(avg(self.metrics["groundedness_scores"]), 3),
            "avg_freshness_minutes": round(avg(self.metrics["freshness_ages"]) / 60, 1),
            "total_queries": len(self.metrics["relevance_scores"]),
        }


class DriftDetector:
    """Detect when context quality is degrading over time."""

    def __init__(self, baseline: dict, alert_threshold: float = 0.15):
        self.baseline = baseline
        self.threshold = alert_threshold

    def check(self, current: dict) -> list:
        """Compare current metrics against baseline. Return alerts."""
        alerts = []
        for metric, baseline_value in self.baseline.items():
            current_value = current.get(metric, 0)
            drift = baseline_value - current_value

            if drift > self.threshold:
                alerts.append({
                    "metric": metric,
                    "baseline": baseline_value,
                    "current": current_value,
                    "drift": round(drift, 3),
                    "severity": "critical" if drift > self.threshold * 2 else "warning"
                })
        return alerts


# =============================================================================
# Section 7: Context Validation
# =============================================================================

@dataclass
class ValidationResult:
    """Result of context validation."""
    context: dict
    warnings: List[str]
    valid: bool


class ContextValidator:
    """Validate assembled context before sending to LLM."""

    def __init__(self, max_age_seconds: int = 86400, min_relevance: float = 0.3):
        self.max_age = max_age_seconds
        self.min_relevance = min_relevance

    def validate(self, query: str, context: dict) -> ValidationResult:
        """Check context quality. Returns validated context and warnings."""
        warnings = []
        validated = {}

        for component, content in context.items():
            if component in ("system_prompt", "user_query"):
                validated[component] = content
                continue

            # Check for empty content
            if not content or (isinstance(content, str) and not content.strip()):
                warnings.append(f"{component} is empty")
                validated[component] = content
                continue

            # Check token budget
            tokens = estimate_tokens(content)
            if tokens > 5000:
                warnings.append(
                    f"{component} is large ({tokens} tokens), consider trimming"
                )

            validated[component] = content

        return ValidationResult(
            context=validated,
            warnings=warnings,
            valid=len(warnings) == 0
        )


# =============================================================================
# Section 8: Cost Tracking
# =============================================================================

class BudgetStatus(Enum):
    OK = "OK"
    WARNING = "WARNING"
    EXCEEDED = "EXCEEDED"


class CostTracker:
    """Track LLM costs for budget management."""

    # Default pricing (as of early 2026, check current rates)
    DEFAULT_PRICING = {
        "claude-3-5-sonnet": {"input": 3.00, "output": 15.00},
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "claude-3-haiku": {"input": 0.25, "output": 1.25},
        "default": {"input": 3.00, "output": 15.00},
    }

    def __init__(self, pricing: Optional[dict] = None):
        self.pricing = pricing or self.DEFAULT_PRICING
        self.daily_totals: Dict[str, float] = {}
        self.model_totals: Dict[str, float] = {}
        self.requests: List[dict] = []

    def record(
        self,
        user_id: str,
        input_tokens: int,
        output_tokens: int,
        model: str
    ) -> float:
        """Record cost for a request. Returns cost in dollars."""
        model_price = self.pricing.get(model, self.pricing.get("default", {}))

        input_cost = (input_tokens / 1_000_000) * model_price.get("input", 0)
        output_cost = (output_tokens / 1_000_000) * model_price.get("output", 0)
        total = input_cost + output_cost

        # Track by user
        self.daily_totals[user_id] = self.daily_totals.get(user_id, 0) + total

        # Track by model
        self.model_totals[model] = self.model_totals.get(model, 0) + total

        # Store request detail
        self.requests.append({
            "user_id": user_id,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": total,
            "timestamp": datetime.utcnow().isoformat(),
        })

        return total

    def get_daily_spend(self, user_id: str = None) -> float:
        """Get today's spend, optionally filtered by user."""
        if user_id:
            return self.daily_totals.get(user_id, 0)
        return sum(self.daily_totals.values())

    def check_budget(self, threshold: float) -> BudgetStatus:
        """Check if approaching or exceeding budget."""
        daily = self.get_daily_spend()
        if daily >= threshold:
            return BudgetStatus.EXCEEDED
        elif daily >= threshold * 0.8:
            return BudgetStatus.WARNING
        return BudgetStatus.OK

    def get_top_users(self, n: int = 10) -> list:
        """Get top N users by spend."""
        return sorted(
            self.daily_totals.items(),
            key=lambda x: -x[1]
        )[:n]


# =============================================================================
# Section 9: Prompt Versioning
# =============================================================================

class PromptRegistry:
    """Manage versioned prompts outside of application code."""

    def __init__(self):
        self.prompts: Dict[str, dict] = {}
        self._version_counters: Dict[str, int] = {}

    def register(self, name: str, content: str, metadata: dict = None) -> str:
        """Register a new prompt version. Returns version ID."""
        version_id = self._next_version(name)
        self.prompts[f"{name}:{version_id}"] = {
            "content": content,
            "version": version_id,
            "created_at": datetime.utcnow().isoformat(),
            "metadata": metadata or {},
            "status": "draft"
        }
        return version_id

    def promote(self, name: str, version_id: str):
        """Mark a prompt version as the active production version."""
        key = f"{name}:{version_id}"
        if key not in self.prompts:
            raise ValueError(f"Prompt {key} not found")

        # Demote current production version
        for k, v in self.prompts.items():
            if k.startswith(f"{name}:") and v["status"] == "production":
                v["status"] = "archived"

        self.prompts[key]["status"] = "production"

    def get_active(self, name: str) -> dict:
        """Get the current production version of a prompt."""
        for k, v in self.prompts.items():
            if k.startswith(f"{name}:") and v["status"] == "production":
                return v
        raise ValueError(f"No production version found for {name}")

    def rollback(self, name: str) -> str:
        """Revert to the previous production version."""
        versions = sorted(
            [(k, v) for k, v in self.prompts.items()
             if k.startswith(f"{name}:") and v["status"] in ("production", "archived")],
            key=lambda x: x[1]["created_at"],
            reverse=True
        )

        if len(versions) < 2:
            raise ValueError("No previous version to rollback to")

        versions[0][1]["status"] = "rolled_back"
        versions[1][1]["status"] = "production"
        return versions[1][0]

    def list_versions(self, name: str) -> list:
        """List all versions for a prompt."""
        return [
            {"key": k, **v}
            for k, v in self.prompts.items()
            if k.startswith(f"{name}:")
        ]

    def _next_version(self, name: str) -> str:
        """Generate next version number for a prompt."""
        counter = self._version_counters.get(name, 0) + 1
        self._version_counters[name] = counter
        return f"v{counter}"


# =============================================================================
# Section 10: A/B Testing
# =============================================================================

class ContextABTest:
    """A/B test two context strategies in production."""

    def __init__(self, name: str, split_ratio: float = 0.5):
        self.name = name
        self.split_ratio = split_ratio
        self.results_a: List[dict] = []
        self.results_b: List[dict] = []

    def assign_variant(self, user_id: str) -> str:
        """Deterministically assign user to variant A or B."""
        hash_val = int(hashlib.md5(
            f"{self.name}:{user_id}".encode()
        ).hexdigest(), 16) % 100
        return "A" if hash_val < (self.split_ratio * 100) else "B"

    def record_result(self, variant: str, metrics: dict):
        """Record outcome metrics for a variant."""
        metrics["timestamp"] = datetime.utcnow().isoformat()
        if variant == "A":
            self.results_a.append(metrics)
        else:
            self.results_b.append(metrics)

    def get_comparison(self) -> dict:
        """Compare variants across key metrics."""
        def summarize(results):
            if not results:
                return {"count": 0}
            return {
                "count": len(results),
                "avg_quality": round(
                    sum(r.get("quality", 0) for r in results) / len(results), 3
                ),
                "avg_latency_ms": round(
                    sum(r.get("latency_ms", 0) for r in results) / len(results), 1
                ),
                "avg_cost": round(
                    sum(r.get("cost", 0) for r in results) / len(results), 6
                ),
                "avg_relevance": round(
                    sum(r.get("relevance", 0) for r in results) / len(results), 3
                ),
            }

        return {
            "test_name": self.name,
            "variant_a": summarize(self.results_a),
            "variant_b": summarize(self.results_b),
            "sample_size": len(self.results_a) + len(self.results_b),
        }

    def has_winner(self, min_samples: int = 500, quality_threshold: float = 0.05) -> Optional[str]:
        """Check if there's a statistically meaningful winner."""
        if len(self.results_a) < min_samples or len(self.results_b) < min_samples:
            return None

        comparison = self.get_comparison()
        qa = comparison["variant_a"]["avg_quality"]
        qb = comparison["variant_b"]["avg_quality"]

        if qa - qb > quality_threshold:
            return "A"
        elif qb - qa > quality_threshold:
            return "B"
        return None


# =============================================================================
# Section 11: Metrics Collection
# =============================================================================

class MetricsCollector:
    """Collect metrics for monitoring."""

    def __init__(self):
        self.requests: List[dict] = []
        self.errors: List[dict] = []
        self.cache_hits = 0
        self.cache_misses = 0

    def record(
        self,
        request_id: str,
        user_id: str,
        latency: float,
        tokens: int,
        cost: float,
        model: str,
        degraded: bool = False
    ) -> None:
        """Record request metrics."""
        self.requests.append({
            "request_id": request_id,
            "user_id": user_id,
            "latency_ms": round(latency * 1000, 1),
            "tokens": tokens,
            "cost": cost,
            "model": model,
            "degraded": degraded,
            "timestamp": datetime.utcnow().isoformat(),
        })

    def record_error(self, request_id: str, error_type: str) -> None:
        """Record error."""
        self.errors.append({
            "request_id": request_id,
            "error_type": error_type,
            "timestamp": datetime.utcnow().isoformat(),
        })

    def record_cache_hit(self, request_id: str) -> None:
        """Record cache hit."""
        self.cache_hits += 1

    def current_latency_p95(self) -> float:
        """Get 95th percentile latency in milliseconds."""
        if not self.requests:
            return 0.0
        latencies = sorted([r["latency_ms"] for r in self.requests[-100:]])
        idx = int(len(latencies) * 0.95)
        return latencies[min(idx, len(latencies) - 1)]

    def error_rate(self, window: int = 100) -> float:
        """Get recent error rate."""
        recent_requests = len(self.requests[-window:])
        recent_errors = sum(
            1 for e in self.errors
            if e["request_id"] in {r["request_id"] for r in self.requests[-window:]}
        )
        if recent_requests == 0:
            return 0.0
        return recent_errors / recent_requests

    def summary(self) -> dict:
        """Get summary of collected metrics."""
        if not self.requests:
            return {"total_requests": 0}

        recent = self.requests[-100:]
        latencies = [r["latency_ms"] for r in recent]
        costs = [r["cost"] for r in recent]
        degraded_count = sum(1 for r in recent if r["degraded"])

        return {
            "total_requests": len(self.requests),
            "total_errors": len(self.errors),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
            "p95_latency_ms": round(self.current_latency_p95(), 1),
            "avg_cost": round(sum(costs) / len(costs), 6),
            "degradation_rate": round(degraded_count / len(recent), 3),
            "cache_hits": self.cache_hits,
        }


# =============================================================================
# Section 12: Production Response and Utilities
# =============================================================================

@dataclass
class ProductionResponse:
    """Response from production system."""
    success: bool
    response: str = ""
    model_used: str = ""
    tokens_used: int = 0
    cost: float = 0.0
    degraded: bool = False
    latency_ms: int = 0
    request_id: str = ""
    error_code: str = ""
    error_message: str = ""
    retry_after: int = 0


def generate_request_id() -> str:
    """Generate a unique request ID."""
    return f"req_{uuid.uuid4().hex[:12]}"


# =============================================================================
# Section 13: Usage Examples
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Context Engineering — Production Design Examples")
    print("=" * 60)

    # ---- Example 1: Context Budget Calculator ----
    print("\n1. COST ESTIMATION")
    print("-" * 40)
    calculator = ContextBudgetCalculator(
        input_price_per_million=3.00,
        output_price_per_million=15.00
    )

    typical_query = calculator.estimate_query_cost(
        system_prompt_tokens=500,
        memory_tokens=400,
        rag_tokens=2000,
        conversation_tokens=1000,
        query_tokens=100,
        expected_output_tokens=500
    )
    print(f"   Input tokens: {typical_query['total_input_tokens']}")
    print(f"   Output tokens: {typical_query['output_tokens']}")
    print(f"   Cost per query: ${typical_query['total_cost']:.4f}")
    monthly = calculator.project_monthly(1000, typical_query['total_cost'])
    print(f"   Projected monthly (1000 queries/day): ${monthly:,.2f}")

    # ---- Example 2: Context Budget Allocation ----
    print("\n2. CONTEXT BUDGET ALLOCATION")
    print("-" * 40)
    budget = ContextBudget()
    components = {
        "system_prompt": "You are a helpful coding assistant. " * 20,
        "user_query": "Explain how the authentication module works " * 10,
        "memory": "User prefers Python. Last worked on auth module. " * 5,
        "rag": "The auth module uses JWT tokens for session management. " * 30,
        "conversation": "Previous Q: How do I set up the project? A: Run npm install. " * 15,
    }
    allocated = budget.allocate(components)
    for name, content in allocated.items():
        tokens = estimate_tokens(content)
        limit = getattr(budget, name, 1000)
        status = "OK" if tokens <= limit else "TRUNCATED"
        print(f"   {name}: {tokens} tokens (limit: {limit}) [{status}]")
    remaining = budget.remaining(allocated)
    print(f"   Remaining budget: {remaining} tokens")

    # ---- Example 3: Context Caching ----
    print("\n3. CONTEXT CACHING")
    print("-" * 40)
    cache = ContextCache(default_ttl=300)
    cache.put("codebase:abc123:summary", "This is a React application with...")
    cache.put("codebase:abc123:auth", "Authentication uses JWT tokens...")

    # Hit
    result = cache.get("codebase:abc123:summary")
    print(f"   Cache hit: {result is not None} (value: '{result[:40]}...')")

    # Miss
    result = cache.get("codebase:xyz789:summary")
    print(f"   Cache miss: {result is None}")

    # Invalidation
    removed = cache.invalidate("abc123")
    print(f"   Invalidated {removed} entries for 'abc123'")
    print(f"   Cache stats: {cache.stats()}")

    # ---- Example 4: Token-Based Rate Limiting ----
    print("\n4. RATE LIMITING")
    print("-" * 40)
    storage = InMemoryRateLimitStorage()
    limiter = TokenRateLimiter(
        tokens_per_minute=10_000,
        tokens_per_day=100_000,
        storage=storage
    )

    # Normal request
    result = limiter.check_and_consume("user_123", 500)
    print(f"   Request 1 (500 tokens): allowed={result.allowed}")
    print(f"   Remaining minute: {result.remaining_minute}")
    print(f"   Remaining day: {result.remaining_day}")

    # Large request
    result = limiter.check_and_consume("user_123", 9_600)
    print(f"   Request 2 (9600 tokens): allowed={result.allowed}")

    # This should fail (exceeds minute limit)
    result = limiter.check_and_consume("user_123", 500)
    print(f"   Request 3 (500 tokens): allowed={result.allowed}, reason={result.reason}")
    print(f"   Retry after: {result.retry_after_seconds}s")

    # ---- Example 5: Circuit Breaker ----
    print("\n5. CIRCUIT BREAKER")
    print("-" * 40)
    cb = ContextCircuitBreaker(
        failure_threshold=3,
        recovery_timeout=5,
        name="rag_service"
    )

    print(f"   Initial state: {cb.state}")
    print(f"   Allow request: {cb.allow_request()}")

    # Simulate failures
    for i in range(3):
        cb.record_failure()
        print(f"   After failure {i+1}: state={cb.state}")

    print(f"   Allow request (open): {cb.allow_request()}")

    # Wait for recovery timeout
    print(f"   Waiting for recovery...")
    time.sleep(0.1)  # Shortened for demo
    cb.last_failure_time = time.time() - 6  # Simulate timeout elapsed
    print(f"   Allow request (after timeout): {cb.allow_request()}")
    print(f"   State: {cb.state}")

    # Recovery
    for i in range(3):
        cb.record_success()
    print(f"   After 3 successes: state={cb.state}")
    print(f"   Circuit status: {cb.status()}")

    # ---- Example 6: Graceful Context Builder ----
    print("\n6. GRACEFUL CONTEXT BUILDER")
    print("-" * 40)
    builder = GracefulContextBuilder(
        system_prompt="You are CodebaseAI, a coding assistant."
    )

    for level in ["normal", "tight", "minimal"]:
        result = builder.build(
            query="How does the auth module work?",
            budget=ContextBudget(),
            constraint_level=level,
            memory_items=["User prefers Python", "Last worked on auth", "Senior developer"],
            rag_results=[
                "Auth module uses JWT tokens",
                "Login endpoint at /api/auth/login",
                "Token refresh every 30 minutes",
                "OAuth2 integration available",
                "Rate limiting on auth endpoints",
            ],
            conversation_history=[
                "Q: How do I set up the project?",
                "A: Run npm install first.",
                "Q: What database does it use?",
                "A: PostgreSQL with Prisma ORM.",
            ],
        )
        print(f"   Level '{level}': {result.total_tokens} tokens, degraded={result.degraded}")

    # ---- Example 7: Context Quality Monitor ----
    print("\n7. CONTEXT QUALITY MONITORING")
    print("-" * 40)
    monitor = ContextQualityMonitor()

    # Simulate production queries
    import random
    random.seed(42)
    for i in range(50):
        monitor.record_query(
            retrieved_chunks=10,
            relevant_chunks=random.randint(5, 10),
            context_tokens=random.randint(2000, 5000),
            referenced_tokens=random.randint(800, 2500),
            response_grounded=random.random() > 0.1,
            context_age_seconds=random.uniform(60, 7200),
        )

    summary = monitor.get_summary()
    print(f"   Average relevance: {summary['avg_relevance']}")
    print(f"   Average utilization: {summary['avg_utilization']}")
    print(f"   Groundedness rate: {summary['groundedness_rate']}")
    print(f"   Avg freshness: {summary['avg_freshness_minutes']} minutes")
    print(f"   Total queries tracked: {summary['total_queries']}")

    # Drift detection
    baseline = {
        "avg_relevance": 0.85,
        "avg_utilization": 0.60,
        "groundedness_rate": 0.95,
    }
    detector = DriftDetector(baseline, alert_threshold=0.10)
    alerts = detector.check(summary)
    if alerts:
        for alert in alerts:
            print(f"   ALERT: {alert['metric']} drifted {alert['drift']} "
                  f"({alert['baseline']} -> {alert['current']}) [{alert['severity']}]")
    else:
        print("   No drift detected")

    # ---- Example 8: Cost Tracking ----
    print("\n8. COST TRACKING")
    print("-" * 40)
    tracker = CostTracker()

    # Simulate queries
    users = ["user_a", "user_b", "user_c"]
    models = ["claude-3-5-sonnet", "gpt-4o-mini", "claude-3-haiku"]
    for i in range(20):
        user = users[i % 3]
        model = models[i % 3]
        cost = tracker.record(
            user_id=user,
            input_tokens=random.randint(1000, 5000),
            output_tokens=random.randint(200, 1000),
            model=model
        )

    print(f"   Total daily spend: ${tracker.get_daily_spend():.4f}")
    print(f"   Budget status ($1.00 limit): {tracker.check_budget(1.0).value}")
    print(f"   Top users:")
    for user, spend in tracker.get_top_users(3):
        print(f"      {user}: ${spend:.4f}")

    # ---- Example 9: Prompt Versioning ----
    print("\n9. PROMPT VERSIONING")
    print("-" * 40)
    registry = PromptRegistry()

    # Register initial version
    v1 = registry.register(
        "codebase_ai",
        "You are CodebaseAI, a helpful coding assistant.",
        metadata={"author": "team", "change": "initial"}
    )
    registry.promote("codebase_ai", v1)
    print(f"   Registered and promoted: {v1}")

    # Register improved version
    v2 = registry.register(
        "codebase_ai",
        "You are CodebaseAI, an expert coding assistant. Always explain your reasoning.",
        metadata={"author": "team", "change": "added reasoning instruction"}
    )
    registry.promote("codebase_ai", v2)
    print(f"   Promoted new version: {v2}")

    # Get active
    active = registry.get_active("codebase_ai")
    print(f"   Active version: {active['version']}")
    print(f"   Content: '{active['content'][:50]}...'")

    # Rollback
    rolled_back = registry.rollback("codebase_ai")
    active = registry.get_active("codebase_ai")
    print(f"   After rollback: {active['version']}")

    # List all versions
    versions = registry.list_versions("codebase_ai")
    print(f"   Total versions: {len(versions)}")
    for v in versions:
        print(f"      {v['version']}: status={v['status']}")

    # ---- Example 10: A/B Testing ----
    print("\n10. A/B TESTING")
    print("-" * 40)
    test = ContextABTest("rag_chunk_count", split_ratio=0.5)

    # Simulate users
    for i in range(200):
        user_id = f"user_{i}"
        variant = test.assign_variant(user_id)

        # Simulate different performance per variant
        if variant == "A":
            metrics = {
                "quality": random.uniform(0.7, 0.9),
                "latency_ms": random.uniform(2000, 4000),
                "cost": random.uniform(0.03, 0.05),
                "relevance": random.uniform(0.35, 0.55),
            }
        else:
            metrics = {
                "quality": random.uniform(0.75, 0.95),
                "latency_ms": random.uniform(2500, 4500),
                "cost": random.uniform(0.02, 0.035),
                "relevance": random.uniform(0.6, 0.85),
            }

        test.record_result(variant, metrics)

    comparison = test.get_comparison()
    print(f"   Test: {comparison['test_name']}")
    print(f"   Sample size: {comparison['sample_size']}")
    print(f"   Variant A: quality={comparison['variant_a']['avg_quality']}, "
          f"cost=${comparison['variant_a']['avg_cost']:.4f}, "
          f"relevance={comparison['variant_a']['avg_relevance']}")
    print(f"   Variant B: quality={comparison['variant_b']['avg_quality']}, "
          f"cost=${comparison['variant_b']['avg_cost']:.4f}, "
          f"relevance={comparison['variant_b']['avg_relevance']}")

    winner = test.has_winner(min_samples=50)
    print(f"   Winner (min 50 samples): {winner or 'No clear winner'}")

    # ---- Example 11: Metrics Collection ----
    print("\n11. METRICS DASHBOARD")
    print("-" * 40)
    metrics = MetricsCollector()

    # Simulate requests
    for i in range(50):
        req_id = generate_request_id()
        metrics.record(
            request_id=req_id,
            user_id=f"user_{i % 5}",
            latency=random.uniform(1.0, 8.0),
            tokens=random.randint(2000, 8000),
            cost=random.uniform(0.01, 0.05),
            model=random.choice(["claude-3-5-sonnet", "gpt-4o-mini"]),
            degraded=random.random() > 0.85,
        )
        if random.random() > 0.95:
            metrics.record_error(req_id, "timeout")

    summary = metrics.summary()
    print(f"   Total requests: {summary['total_requests']}")
    print(f"   Total errors: {summary['total_errors']}")
    print(f"   Avg latency: {summary['avg_latency_ms']}ms")
    print(f"   P95 latency: {summary['p95_latency_ms']}ms")
    print(f"   Avg cost: ${summary['avg_cost']:.4f}")
    print(f"   Degradation rate: {summary['degradation_rate']}")

    # ---- Example 12: Response Mode Selection ----
    print("\n12. RESPONSE MODE SELECTION")
    print("-" * 40)
    for remaining in [500, 3000, 8000]:
        mode = select_response_mode(remaining, latency_target=5.0, current_latency=2.0)
        print(f"   Remaining budget {remaining}: mode={mode}")

    print("\n" + "=" * 60)
    print("All examples complete.")
    print("=" * 60)
