"""
Chapter 13: Debugging and Observability — Code Examples from Context Engineering book.

This module contains observability infrastructure for AI systems, including distributed
tracing, structured logging, context preservation, alert design, drift detection,
and incident response patterns.

Run directly: python debugging_observability.py
All examples are self-contained and produce sample output.
"""

import logging
import time
import statistics
import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List, Callable


# --- Section: Structured Logging ---

class StructuredLogger:
    """
    Logger that outputs structured JSON for easy parsing.

    Structured logs are machine-parseable, searchable, and can be aggregated
    by log management tools (ELK, Grafana Loki, CloudWatch, etc.).

    Example output:
        {"timestamp": "2026-01-15T03:05:00", "service": "codebaseai",
         "level": "INFO", "event": "retrieval_complete", "doc_count": 5}
    """

    def __init__(self, service_name: str):
        self.service_name = service_name
        self.logger = logging.getLogger(service_name)
        self._log_buffer: List[Dict[str, Any]] = []  # For testing/inspection

    def _emit(self, level: str, event: str, **kwargs) -> Dict[str, Any]:
        """Internal: create and emit a structured log entry."""
        import json
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "service": self.service_name,
            "level": level,
            "event": event,
            **kwargs
        }
        self._log_buffer.append(log_data)
        log_str = json.dumps(log_data)
        if level == "ERROR":
            self.logger.error(log_str)
        elif level == "WARNING":
            self.logger.warning(log_str)
        else:
            self.logger.info(log_str)
        return log_data

    def info(self, event: str, **kwargs) -> Dict[str, Any]:
        """Log info event with structured data."""
        return self._emit("INFO", event, **kwargs)

    def error(self, event: str, **kwargs) -> Dict[str, Any]:
        """Log error event with structured data."""
        return self._emit("ERROR", event, **kwargs)

    def warning(self, event: str, **kwargs) -> Dict[str, Any]:
        """Log warning event with structured data."""
        return self._emit("WARNING", event, **kwargs)

    def get_recent_logs(self, count: int = 10) -> List[Dict[str, Any]]:
        """Get recent log entries (useful for testing and debugging)."""
        return self._log_buffer[-count:]


# --- Section: Distributed Tracing ---

@dataclass
class Span:
    """
    Represents a span in distributed tracing.

    A span captures a unit of work — a function call, an API request,
    a database query. Spans nest to form a trace tree showing how
    a request flows through the system.

    Attributes follow the OpenTelemetry gen_ai namespace conventions
    where applicable (gen_ai.system, gen_ai.request.model, etc.).
    """
    name: str
    span_id: str = ""
    parent_id: str = ""
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    children: List['Span'] = field(default_factory=list)
    status: str = "OK"
    status_message: str = ""

    @property
    def duration_ms(self) -> float:
        """Duration of span in milliseconds."""
        end = self.end_time or time.time()
        return (end - self.start_time) * 1000

    def end(self):
        """Mark span as ended."""
        self.end_time = time.time()

    def set_attribute(self, key: str, value: Any):
        """Set a span attribute (follows OTel gen_ai conventions)."""
        self.attributes[key] = value

    def set_status(self, status: str, message: str = ""):
        """Set span status."""
        self.status = status
        self.status_message = message

    def to_dict(self) -> Dict[str, Any]:
        """Serialize span for export."""
        return {
            "name": self.name,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "duration_ms": round(self.duration_ms, 1),
            "attributes": self.attributes,
            "status": self.status,
            "children": [c.to_dict() for c in self.children],
        }


class DistributedTracer:
    """
    Tracer that creates spans for distributed tracing.

    In production, you'd use OpenTelemetry SDK directly. This implementation
    demonstrates the concepts without requiring the OTel dependency.
    """

    def __init__(self, service_name: str):
        self.service_name = service_name
        self.spans: List[Span] = []
        self.current_span: Optional[Span] = None
        self._span_counter = 0

    def _generate_span_id(self) -> str:
        """Generate a unique span ID."""
        self._span_counter += 1
        return f"span_{self._span_counter:04d}"

    def start_span(self, name: str, trace_id: str) -> Span:
        """Start a new root span."""
        span = Span(name=name, span_id=self._generate_span_id())
        span.set_attribute("trace_id", trace_id)
        span.set_attribute("service", self.service_name)
        self.current_span = span
        self.spans.append(span)
        return span

    def start_child_span(self, parent: Span, name: str) -> Span:
        """Start a child span under a parent."""
        span = Span(
            name=name,
            span_id=self._generate_span_id(),
            parent_id=parent.span_id
        )
        parent.children.append(span)
        self.current_span = span
        self.spans.append(span)
        return span

    def get_trace(self) -> List[Dict[str, Any]]:
        """Get complete trace data for all spans."""
        return [s.to_dict() for s in self.spans]

    def print_trace_tree(self, span: Optional[Span] = None, indent: int = 0):
        """Print a visual trace tree (for debugging)."""
        if span is None:
            # Find root spans
            root_spans = [s for s in self.spans if not s.parent_id]
            for root in root_spans:
                self.print_trace_tree(root, indent)
            return

        prefix = "  " * indent + ("├── " if indent > 0 else "")
        status_icon = "✓" if span.status == "OK" else "✗"
        print(f"{prefix}[{span.name}] {span.duration_ms:.0f}ms {status_icon}")
        for child in span.children:
            self.print_trace_tree(child, indent + 1)


# --- Section: Context Snapshots ---

class ContextSnapshotStore:
    """
    Store context snapshots for request reproduction and debugging.

    Context snapshots preserve the exact inputs to the model so you can
    replay any request deterministically. This is the foundation of
    "deterministic replay" debugging for non-deterministic AI systems.

    In production, use tiered retention:
    - Full snapshots for 7 days (allows exact reproduction)
    - Metadata-only for 30 days (allows investigation without reproduction)
    - Aggregate metrics indefinitely (trend analysis)
    """

    def __init__(self, retention_days: int = 7):
        self.retention_days = retention_days
        self.snapshots: Dict[str, Dict[str, Any]] = {}
        self._access_log: Dict[str, int] = {}  # Track access patterns

    def save(self, request_id: str, context: Dict[str, Any]) -> None:
        """Save full context snapshot."""
        self.snapshots[request_id] = {
            "request_id": request_id,
            "timestamp": datetime.utcnow().isoformat(),
            "content_hash": self._hash_content(context),
            **context
        }

    def update(self, request_id: str, context: Dict[str, Any]) -> None:
        """Update existing snapshot with additional data (e.g., response)."""
        if request_id in self.snapshots:
            self.snapshots[request_id].update(context)

    def load(self, request_id: str) -> Optional[Dict[str, Any]]:
        """Load context snapshot for reproduction."""
        self._access_log[request_id] = self._access_log.get(request_id, 0) + 1
        return self.snapshots.get(request_id)

    def cleanup_old(self) -> int:
        """Remove snapshots older than retention period. Returns count removed."""
        cutoff = datetime.utcnow().timestamp() - (self.retention_days * 86400)
        to_delete = [
            rid for rid, snapshot in self.snapshots.items()
            if datetime.fromisoformat(snapshot["timestamp"]).timestamp() < cutoff
        ]
        for rid in to_delete:
            del self.snapshots[rid]
        return len(to_delete)

    def get_storage_stats(self) -> Dict[str, Any]:
        """Get storage statistics for monitoring."""
        import sys
        total_size = sum(
            sys.getsizeof(str(v)) for v in self.snapshots.values()
        )
        return {
            "total_snapshots": len(self.snapshots),
            "estimated_bytes": total_size,
            "oldest_snapshot": min(
                (s["timestamp"] for s in self.snapshots.values()),
                default=None
            ),
            "most_accessed": max(
                self._access_log.items(),
                key=lambda x: x[1],
                default=(None, 0)
            ),
        }

    @staticmethod
    def _hash_content(content: dict) -> str:
        """Hash content for integrity verification."""
        import json
        content_str = json.dumps(content, sort_keys=True, default=str)
        return hashlib.sha256(content_str.encode()).hexdigest()[:16]


# --- Section: Request Observer ---

class RequestObserver:
    """
    Observability context manager for a single request.

    Coordinates logging, metrics, tracing, and snapshot capture
    for one request lifecycle. Use as a context manager:

        with observability.start_request("req_123") as obs:
            obs.record_decision("routing", "rag", "query contains code")
            obs.save_context({"messages": messages, "model": "claude-3"})
    """

    def __init__(self, request_id: str, logger, metrics, tracer, context_store):
        self.request_id = request_id
        self.logger = logger
        self.metrics = metrics
        self.tracer = tracer
        self.context_store = context_store
        self.span: Optional[Span] = None
        self.start_time = time.time()
        self.decisions: List[Dict[str, str]] = []

    def __enter__(self):
        self.span = self.tracer.start_span("request", self.request_id)
        self.metrics.increment("requests_started")
        self.logger.info("request_started", request_id=self.request_id)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        duration_ms = (time.time() - self.start_time) * 1000

        if exc_type:
            self.metrics.increment("requests_failed", error=exc_type.__name__)
            self.logger.error("request_failed",
                              request_id=self.request_id,
                              error=str(exc_val),
                              duration_ms=round(duration_ms, 1))
            if self.span:
                self.span.set_status("ERROR", str(exc_val))
        else:
            self.metrics.increment("requests_succeeded")
            self.logger.info("request_complete",
                             request_id=self.request_id,
                             duration_ms=round(duration_ms, 1))
            if self.span:
                self.span.set_status("OK")

        if self.span:
            self.span.set_attribute("duration_ms", round(duration_ms, 1))
            self.span.set_attribute("decisions", self.decisions)
            self.span.end()

        self.metrics.histogram("request_duration_ms", duration_ms)

    def stage(self, name: str) -> Span:
        """Create a child span for a processing stage."""
        return self.tracer.start_child_span(self.span or Span("root"), name)

    def save_context(self, context: dict):
        """Preserve full context for reproduction."""
        self.context_store.save(self.request_id, context)

    def record_decision(self, decision_type: str, decision: str, reason: str):
        """Record a decision point for debugging."""
        entry = {"type": decision_type, "decision": decision, "reason": reason}
        self.decisions.append(entry)
        self.logger.info("decision",
                         request_id=self.request_id,
                         decision_type=decision_type,
                         decision=decision,
                         reason=reason)


# --- Section: Metrics Collection ---

class MetricsCollector:
    """
    Collect metrics for monitoring and alerting.

    In production, use Prometheus client or OpenTelemetry Metrics SDK.
    This implementation demonstrates metric types without dependencies.

    Three metric types:
    - Counters: Only go up (requests_total, errors_total)
    - Histograms: Distribution of values (latency, token_count)
    - Gauges: Current value, can go up or down (active_requests, quality_score)
    """

    def __init__(self, service_name: str):
        self.service_name = service_name
        self.counters: Dict[str, int] = {}
        self.histograms: Dict[str, List[float]] = {}
        self.gauges: Dict[str, float] = {}

    def increment(self, name: str, amount: int = 1, **labels) -> None:
        """Increment a counter metric."""
        import json
        key = f"{name}:{json.dumps(labels, sort_keys=True)}"
        self.counters[key] = self.counters.get(key, 0) + amount

    def histogram(self, name: str, value: float, **labels) -> None:
        """Record a value in a histogram distribution."""
        import json
        key = f"{name}:{json.dumps(labels, sort_keys=True)}"
        if key not in self.histograms:
            self.histograms[key] = []
        self.histograms[key].append(value)

    def gauge(self, name: str, value: float, **labels) -> None:
        """Set a gauge to current value."""
        import json
        key = f"{name}:{json.dumps(labels, sort_keys=True)}"
        self.gauges[key] = value

    def get_counter(self, name: str) -> int:
        """Get total counter value across all label combinations."""
        return sum(v for k, v in self.counters.items() if k.startswith(name + ":"))

    def get_histogram_stats(self, name: str) -> Dict[str, float]:
        """
        Get histogram statistics: mean, median, p95, p99, min, max, count.

        Example output:
            {"mean": 1075.0, "median": 1075.0, "p95": 1195.0,
             "min": 950.0, "max": 1200.0, "count": 2}
        """
        values = []
        for k, v in self.histograms.items():
            if k.startswith(name + ":"):
                values.extend(v)

        if not values:
            return {}

        sorted_values = sorted(values)
        p95_idx = int(len(sorted_values) * 0.95)
        p99_idx = int(len(sorted_values) * 0.99)

        return {
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "p95": sorted_values[min(p95_idx, len(sorted_values) - 1)],
            "p99": sorted_values[min(p99_idx, len(sorted_values) - 1)],
            "min": min(values),
            "max": max(values),
            "count": len(values),
            "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        }


# --- Section: AI Observability Stack ---

class AIObservabilityStack:
    """
    Complete observability for AI systems.
    Coordinates logs, metrics, traces, and context snapshots.

    This is the central integration point — create one per service
    and use it for all request observation.

    Example:
        obs = AIObservabilityStack("codebaseai")
        with obs.start_request("req_123") as request:
            request.save_context({"messages": messages})
            # ... do work ...
    """

    def __init__(self, service_name: str, config: Optional[Dict] = None):
        self.service_name = service_name
        self.config = config or {}

        # The three pillars
        self.logger = StructuredLogger(service_name)
        self.metrics = MetricsCollector(service_name)
        self.tracer = DistributedTracer(service_name)

        # AI-specific: context preservation
        self.context_store = ContextSnapshotStore(
            retention_days=self.config.get("snapshot_retention_days", 7)
        )

        # Alert system
        self.alert_manager = AlertManager(
            metrics=self.metrics,
            logger=self.logger,
        )

    def start_request(self, request_id: str) -> RequestObserver:
        """Begin observing a request."""
        return RequestObserver(
            request_id=request_id,
            logger=self.logger,
            metrics=self.metrics,
            tracer=self.tracer,
            context_store=self.context_store,
        )


# --- Section: Alert System ---

@dataclass
class AlertRule:
    """
    Definition of an alert condition.

    Supports dynamic thresholds: instead of "alert if latency > 2000ms",
    use "alert if latency > 2x rolling average" which adapts to your system.
    """
    name: str
    metric_name: str
    condition: str  # "above_threshold", "below_threshold", "anomaly"
    threshold: Optional[float] = None
    severity: str = "warning"  # "info", "warning", "critical"
    description: str = ""
    # For dynamic thresholds
    dynamic: bool = False
    stddev_multiplier: float = 3.0  # Alert if > N standard deviations


@dataclass
class Alert:
    """A fired alert with context for investigation."""
    rule_name: str
    severity: str
    current_value: float
    threshold: float
    timestamp: str
    description: str
    context: Dict[str, Any] = field(default_factory=dict)


class AlertManager:
    """
    Alert system for AI observability.

    Supports static thresholds, dynamic thresholds (based on rolling statistics),
    and correlation windows to reduce alert fatigue.

    Key AI-specific alerts:
    - Quality score drops (detect degradation before users complain)
    - Token usage spikes (detect prompt injection or runaway loops)
    - Retrieval score drops (detect knowledge base issues)
    - Cost anomalies (detect unexpected token consumption)
    """

    def __init__(self, metrics: MetricsCollector, logger: StructuredLogger):
        self.metrics = metrics
        self.logger = logger
        self.rules: List[AlertRule] = []
        self.fired_alerts: List[Alert] = []
        self.suppressed_count = 0
        # Correlation window: suppress duplicate alerts within window
        self._recent_alerts: Dict[str, float] = {}
        self.correlation_window_seconds = 300  # 5 minutes

    def add_rule(self, rule: AlertRule) -> None:
        """Register an alert rule."""
        self.rules.append(rule)

    def check_alerts(self) -> List[Alert]:
        """
        Evaluate all rules against current metrics.
        Returns list of newly fired alerts.
        """
        new_alerts = []

        for rule in self.rules:
            stats = self.metrics.get_histogram_stats(rule.metric_name)
            if not stats:
                continue

            current_value = stats.get("mean", 0)
            should_fire = False
            effective_threshold = rule.threshold or 0

            if rule.dynamic:
                # Dynamic threshold: alert if current > mean + N * stdev
                mean = stats["mean"]
                stdev = stats.get("stdev", 0)
                effective_threshold = mean + (rule.stddev_multiplier * stdev)
                should_fire = current_value > effective_threshold
            elif rule.condition == "above_threshold":
                should_fire = current_value > (rule.threshold or float('inf'))
            elif rule.condition == "below_threshold":
                should_fire = current_value < (rule.threshold or float('-inf'))

            if should_fire:
                # Check correlation window — suppress if same alert fired recently
                now = time.time()
                last_fired = self._recent_alerts.get(rule.name, 0)
                if now - last_fired < self.correlation_window_seconds:
                    self.suppressed_count += 1
                    continue

                alert = Alert(
                    rule_name=rule.name,
                    severity=rule.severity,
                    current_value=round(current_value, 3),
                    threshold=round(effective_threshold, 3),
                    timestamp=datetime.utcnow().isoformat(),
                    description=rule.description,
                    context={"stats": stats},
                )
                new_alerts.append(alert)
                self.fired_alerts.append(alert)
                self._recent_alerts[rule.name] = now

                self.logger.warning("alert_fired",
                                    rule=rule.name,
                                    severity=rule.severity,
                                    value=round(current_value, 3),
                                    threshold=round(effective_threshold, 3))

        return new_alerts

    def get_alert_summary(self) -> Dict[str, Any]:
        """Get summary of alert activity."""
        severity_counts = defaultdict(int)
        for alert in self.fired_alerts:
            severity_counts[alert.severity] += 1

        return {
            "total_fired": len(self.fired_alerts),
            "total_suppressed": self.suppressed_count,
            "by_severity": dict(severity_counts),
            "suppression_rate": (
                self.suppressed_count / (len(self.fired_alerts) + self.suppressed_count)
                if (self.fired_alerts or self.suppressed_count) else 0
            ),
        }


# --- Section: Failure Pattern Detection ---

@dataclass
class FailurePattern:
    """Common AI failure pattern with diagnostic guidance."""
    name: str
    symptoms: List[str]
    diagnostic_steps: List[str]
    common_causes: List[str]
    fixes: List[str]


COMMON_FAILURE_PATTERNS = [
    FailurePattern(
        name="Context Rot (Lost in the Middle)",
        symptoms=[
            "Model ignores information clearly present in context",
            "Users say 'I told it X but it acted like it didn't know'",
        ],
        diagnostic_steps=[
            "Check context length (>50% of window?)",
            "Check position of critical info (middle of long context?)",
            "Move critical info to start/end and re-test",
        ],
        common_causes=[
            "Context too long, attention spread thin",
            "Important information in lost-in-middle zone",
            "Critical facts buried in low-signal-density content",
        ],
        fixes=[
            "Summarize or compress older context",
            "Repeat critical information near query",
            "Restructure to put important info at start or end",
        ]
    ),
    FailurePattern(
        name="Retrieval Miss",
        symptoms=[
            "Answer missing despite existing in knowledge base",
            "Low retrieval relevance scores",
        ],
        diagnostic_steps=[
            "Check retrieval logs for what was actually retrieved",
            "Check relevance scores (are they low?)",
            "Run query directly against vector DB, check top-20 results",
            "Compute embedding similarity manually for expected document",
        ],
        common_causes=[
            "Vocabulary mismatch (user says 'refund', docs say 'return policy')",
            "Top-k too low, relevant document at position k+1",
            "Embedding model doesn't capture domain semantics",
        ],
        fixes=[
            "Implement query expansion or reformulation",
            "Use hybrid search (vector + keyword)",
            "Increase top-k with reranking to filter later",
        ]
    ),
    FailurePattern(
        name="Hallucination Despite Grounding",
        symptoms=[
            "Model confidently states facts not in provided context",
            "Generated code references non-existent functions",
        ],
        diagnostic_steps=[
            "Search context snapshot for every factual claim in response",
            "Check if prompt says 'be helpful' without grounding constraint",
            "Check if context is complete enough to answer the question",
        ],
        common_causes=[
            "'Be helpful' instructions override grounding constraints",
            "Context incomplete on topic — model fills gaps from training",
            "Model over-generalizes from patterns in context",
        ],
        fixes=[
            "Add explicit 'only use information from provided context'",
            "Add 'say I don't know if context doesn't contain the answer'",
            "Implement post-generation fact verification against context",
        ]
    ),
    FailurePattern(
        name="Tool Call Failures",
        symptoms=[
            "Wrong tool called or wrong arguments used",
            "Agent ignores available tools entirely",
        ],
        diagnostic_steps=[
            "Check tool definitions for ambiguity or overlap",
            "Check model's tool selection reasoning in logs",
            "Count total tools (>15 often causes decision overload)",
        ],
        common_causes=[
            "Ambiguous tool descriptions (two tools sound similar)",
            "Too many tools causing decision overload",
            "Missing examples in tool definitions",
        ],
        fixes=[
            "Clarify tool descriptions with specific use cases",
            "Add examples of when to use each tool",
            "Implement tool routing (select subset based on query type)",
        ]
    ),
    FailurePattern(
        name="Cascade Failures in Multi-Agent Systems",
        symptoms=[
            "One bad decision causes everything downstream to fail",
            "Planner makes bad plan, all workers execute garbage",
        ],
        diagnostic_steps=[
            "Trace error backward to find originating step",
            "Check if downstream agents blindly trusted upstream output",
            "Check for missing validation at handoff points",
        ],
        common_causes=[
            "No error handling between agents",
            "No validation of intermediate outputs",
            "Agents assume upstream output is correct",
        ],
        fixes=[
            "Validate outputs at each stage before passing downstream",
            "Implement confidence thresholds (reject low-confidence outputs)",
            "Add fallback paths when validation fails",
        ]
    ),
    FailurePattern(
        name="Prompt Injection Symptoms",
        symptoms=[
            "Model suddenly ignores system instructions",
            "Model reveals system prompt content",
            "Unusual token consumption spikes",
        ],
        diagnostic_steps=[
            "Check user input for instruction-like content",
            "Check RAG results for injected instructions",
            "Check tool outputs for unexpected content",
        ],
        common_causes=[
            "Malicious user input containing instructions",
            "RAG retrieved a document with embedded instructions",
            "Tool returned content that looks like instructions",
        ],
        fixes=[
            "Input sanitization and filtering",
            "Clear delimiter-based separation of untrusted content",
            "Output validation for unexpected behavior",
        ]
    ),
]


class FailurePatternDetector:
    """
    Detect common failure patterns from request snapshots.

    Automatically checks a request's metadata against known failure
    pattern signatures and returns likely matches with diagnostic guidance.
    """

    def __init__(self, patterns: Optional[List[FailurePattern]] = None):
        self.patterns = patterns or COMMON_FAILURE_PATTERNS

    def detect(self, snapshot: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Analyze a request snapshot for failure pattern matches.

        Returns list of detected patterns with confidence and diagnostic steps.

        Example output:
            [{"pattern": "Retrieval Miss", "confidence": 0.8,
              "evidence": "Low retrieval score: 0.32",
              "diagnostic_steps": [...]}]
        """
        detected = []

        # Check for retrieval issues
        retrieval = snapshot.get("context_retrieval", {})
        top_score = retrieval.get("top_score", 1.0)
        result_count = retrieval.get("result_count", 1)

        if result_count == 0:
            detected.append({
                "pattern": "Retrieval Miss",
                "confidence": 0.95,
                "evidence": "No documents retrieved",
                "diagnostic_steps": self.patterns[1].diagnostic_steps,
            })
        elif top_score < 0.5:
            detected.append({
                "pattern": "Retrieval Miss",
                "confidence": 0.7,
                "evidence": f"Low retrieval score: {top_score:.2f}",
                "diagnostic_steps": self.patterns[1].diagnostic_steps,
            })

        # Check for context rot
        assembly = snapshot.get("context_assembly", {})
        total_tokens = assembly.get("total_tokens", 0)
        token_limit = assembly.get("token_limit", 100000)

        if total_tokens > token_limit * 0.7:
            detected.append({
                "pattern": "Context Rot (Lost in the Middle)",
                "confidence": 0.6,
                "evidence": f"Context at {total_tokens/token_limit:.0%} of limit",
                "diagnostic_steps": self.patterns[0].diagnostic_steps,
            })

        # Check for response truncation
        inference = snapshot.get("model_inference", {})
        if inference.get("finish_reason") == "length":
            detected.append({
                "pattern": "Response Truncation",
                "confidence": 0.9,
                "evidence": "finish_reason='length' — response was cut off",
                "diagnostic_steps": [
                    "Increase max_tokens parameter",
                    "Check if context is consuming too much of the window",
                    "Consider splitting into multiple requests",
                ],
            })

        # Check for latency anomalies
        if inference.get("latency_ms", 0) > 10000:
            detected.append({
                "pattern": "Latency Anomaly",
                "confidence": 0.7,
                "evidence": f"Inference took {inference['latency_ms']}ms",
                "diagnostic_steps": [
                    "Check model provider status",
                    "Check input token count (large inputs = slow inference)",
                    "Check for concurrent request queuing",
                ],
            })

        # Check for token usage anomalies (possible prompt injection)
        input_tokens = inference.get("input_tokens", 0)
        output_tokens = inference.get("output_tokens", 0)
        if input_tokens > 50000 or output_tokens > 10000:
            detected.append({
                "pattern": "Token Usage Anomaly",
                "confidence": 0.5,
                "evidence": f"High token usage: {input_tokens} in, {output_tokens} out",
                "diagnostic_steps": [
                    "Check for prompt injection in user input",
                    "Check retrieval — did it return too much content?",
                    "Check for agentic loops that didn't terminate",
                ],
            })

        return detected


# --- Section: Pipeline Investigation ---

class PipelineInvestigator:
    """
    Systematic investigation of pipeline failures.

    Walks through each stage of an AI pipeline looking for anomalies.
    Used during incident investigation to narrow down root cause.
    """

    STAGES = [
        "input_validation",
        "context_retrieval",
        "context_assembly",
        "prompt_construction",
        "model_inference",
        "output_parsing",
        "post_processing",
    ]

    def investigate(self, request_id: str, snapshot: Dict) -> Dict[str, Any]:
        """
        Walk through each stage looking for anomalies.

        Returns investigation report with findings and likely root cause.

        Example output:
            {"request_id": "req_123",
             "findings": [{"stage": "context_retrieval",
                           "anomalies": ["Low retrieval confidence: 0.32"]}],
             "likely_root_cause": "context_retrieval",
             "recommendation": "Check knowledge base freshness and embedding quality"}
        """
        findings = []

        for stage in self.STAGES:
            stage_data = snapshot.get(stage)
            if stage_data:
                anomalies = self._check_stage(stage, stage_data)
                if anomalies:
                    findings.append({
                        "stage": stage,
                        "anomalies": anomalies
                    })

        root_cause = self._identify_root_cause(findings)

        return {
            "request_id": request_id,
            "stages_checked": len([s for s in self.STAGES if snapshot.get(s)]),
            "findings": findings,
            "likely_root_cause": root_cause,
            "recommendation": self._recommend_action(root_cause),
        }

    def _check_stage(self, stage: str, data: dict) -> List[str]:
        """Check a stage for known anomaly patterns."""
        anomalies = []

        if stage == "context_retrieval":
            if data.get("top_score", 1.0) < 0.5:
                anomalies.append(f"Low retrieval confidence: {data['top_score']:.2f}")
            if data.get("result_count", 1) == 0:
                anomalies.append("No documents retrieved")
            if data.get("latency_ms", 0) > 5000:
                anomalies.append(f"Slow retrieval: {data['latency_ms']}ms")

        elif stage == "context_assembly":
            total = data.get("total_tokens", 0)
            limit = data.get("token_limit", 100000)
            if total > limit * 0.9:
                anomalies.append(f"Near token limit: {total}/{limit} ({total/limit:.0%})")
            if total == 0:
                anomalies.append("Empty context assembled")

        elif stage == "model_inference":
            if data.get("finish_reason") == "length":
                anomalies.append("Response truncated due to length limit")
            if data.get("latency_ms", 0) > 10000:
                anomalies.append(f"Unusually slow inference: {data['latency_ms']}ms")
            if data.get("error"):
                anomalies.append(f"Inference error: {data['error']}")

        elif stage == "output_parsing":
            if data.get("parse_error"):
                anomalies.append(f"Parse error: {data['parse_error']}")

        return anomalies

    @staticmethod
    def _identify_root_cause(findings: list) -> str:
        """Identify likely root cause from findings (earliest problematic stage)."""
        if not findings:
            return "no_anomalies_detected"
        # The earliest stage with anomalies is likely the root cause
        return findings[0]["stage"]

    @staticmethod
    def _recommend_action(root_cause: str) -> str:
        """Recommend next investigation action based on root cause."""
        recommendations = {
            "context_retrieval": "Check knowledge base freshness and embedding quality",
            "context_assembly": "Check token budget allocation and context trimming logic",
            "model_inference": "Check model provider status and input token count",
            "output_parsing": "Check model output format against expected schema",
            "input_validation": "Check user input for unusual patterns",
            "no_anomalies_detected": "No obvious anomalies; check quality evaluation criteria",
        }
        return recommendations.get(root_cause, "Review logs for the affected stage")


# --- Section: Drift Detection ---

class DriftDetector:
    """
    Detect model drift by comparing current behavior to historical baseline.

    Model drift occurs when the model's behavior changes over time due to
    provider updates, data changes, or environmental factors. This detector
    compares response characteristics against a saved baseline.

    Usage:
        detector = DriftDetector()
        detector.record_baseline(test_queries, responses)
        # ... time passes, model may have been updated ...
        report = detector.check_drift(test_queries, new_responses)
    """

    def __init__(self, similarity_threshold: float = 0.85):
        self.similarity_threshold = similarity_threshold
        self.baseline: Dict[str, Dict[str, Any]] = {}

    def record_baseline(self, query_id: str, response: str,
                        metadata: Optional[Dict] = None) -> None:
        """Record a baseline response for drift comparison."""
        self.baseline[query_id] = {
            "response": response,
            "response_length": len(response),
            "response_hash": hashlib.sha256(response.encode()).hexdigest()[:16],
            "timestamp": datetime.utcnow().isoformat(),
            "metadata": metadata or {},
        }

    def check_drift(self, query_id: str, current_response: str) -> Dict[str, Any]:
        """
        Compare current response against baseline for a single query.

        Returns drift analysis including magnitude and whether threshold exceeded.

        Example output:
            {"query_id": "q1", "drifted": True, "magnitude": 0.35,
             "length_change": -120, "hash_match": False}
        """
        if query_id not in self.baseline:
            return {"query_id": query_id, "error": "No baseline recorded"}

        baseline = self.baseline[query_id]
        baseline_response = baseline["response"]

        # Simple similarity based on character overlap (in production, use embeddings)
        similarity = self._compute_similarity(baseline_response, current_response)
        length_change = len(current_response) - baseline["response_length"]
        hash_match = (
            hashlib.sha256(current_response.encode()).hexdigest()[:16]
            == baseline["response_hash"]
        )

        drifted = similarity < self.similarity_threshold

        return {
            "query_id": query_id,
            "drifted": drifted,
            "similarity": round(similarity, 3),
            "magnitude": round(1 - similarity, 3),
            "length_change": length_change,
            "hash_match": hash_match,
            "baseline_date": baseline["timestamp"],
        }

    def check_drift_batch(self, responses: Dict[str, str]) -> Dict[str, Any]:
        """
        Check drift across multiple queries. Returns aggregate report.

        Example output:
            {"queries_tested": 10, "drifts_detected": 3, "drift_rate": 0.3,
             "avg_similarity": 0.82, "significant_drifts": [...]}
        """
        results = []
        for query_id, response in responses.items():
            result = self.check_drift(query_id, response)
            if "error" not in result:
                results.append(result)

        if not results:
            return {"queries_tested": 0, "error": "No valid comparisons"}

        drifts = [r for r in results if r["drifted"]]

        return {
            "queries_tested": len(results),
            "drifts_detected": len(drifts),
            "drift_rate": len(drifts) / len(results),
            "avg_similarity": statistics.mean(r["similarity"] for r in results),
            "significant_drifts": sorted(drifts, key=lambda x: x["magnitude"], reverse=True),
        }

    @staticmethod
    def _compute_similarity(text_a: str, text_b: str) -> float:
        """
        Compute text similarity using character n-gram overlap.
        In production, use embedding-based semantic similarity.
        """
        if not text_a or not text_b:
            return 0.0

        # Use 3-gram overlap as a simple similarity metric
        n = 3
        ngrams_a = set(text_a[i:i+n] for i in range(len(text_a) - n + 1))
        ngrams_b = set(text_b[i:i+n] for i in range(len(text_b) - n + 1))

        if not ngrams_a or not ngrams_b:
            return 0.0

        intersection = ngrams_a & ngrams_b
        union = ngrams_a | ngrams_b
        return len(intersection) / len(union)  # Jaccard similarity


# --- Section: Intermittent Failure Analysis ---

class IntermittentFailureAnalyzer:
    """
    Analyze intermittent (non-deterministic) failures by running
    the same request multiple times and analyzing the distribution.

    If failure rate is 100%: deterministic bug (context, retrieval, or prompt issue)
    If failure rate is 0%: transient issue (likely resolved)
    If failure rate is 5-50%: probabilistic issue (temperature, retrieval variation)
    """

    def analyze(
        self,
        query_fn: Callable[[], Dict[str, Any]],
        quality_fn: Callable[[Dict], float],
        n_trials: int = 20,
        quality_threshold: float = 0.7,
    ) -> Dict[str, Any]:
        """
        Run a query multiple times and analyze failure distribution.

        Args:
            query_fn: Function that executes the query, returns response dict
            quality_fn: Function that scores response quality (0-1)
            n_trials: Number of times to run the query
            quality_threshold: Score below which a response is "failed"

        Returns analysis including failure rate, pattern clustering, and diagnosis.

        Example output:
            {"total_trials": 20, "failure_rate": 0.15,
             "failure_patterns": {"incomplete_answer": 2, "hallucination": 1},
             "diagnosis": "Probabilistic — likely temperature-related"}
        """
        results = []

        for i in range(n_trials):
            try:
                response = query_fn()
                score = quality_fn(response)
                results.append({
                    "trial": i,
                    "score": score,
                    "passed": score >= quality_threshold,
                    "response_length": len(str(response)),
                })
            except Exception as e:
                results.append({
                    "trial": i,
                    "score": 0.0,
                    "passed": False,
                    "error": str(e),
                })

        failures = [r for r in results if not r["passed"]]
        successes = [r for r in results if r["passed"]]
        failure_rate = len(failures) / n_trials

        # Diagnose based on failure rate
        if failure_rate == 0:
            diagnosis = "No failures detected — issue may be transient or resolved"
        elif failure_rate == 1.0:
            diagnosis = "Deterministic failure — check context, retrieval, or prompt"
        elif failure_rate < 0.1:
            diagnosis = "Rare failure — likely edge case in temperature sampling"
        elif failure_rate < 0.5:
            diagnosis = "Probabilistic failure — likely temperature or retrieval variation"
        else:
            diagnosis = "Frequent failure — systematic issue, check context quality"

        return {
            "total_trials": n_trials,
            "failure_rate": round(failure_rate, 3),
            "failures": len(failures),
            "successes": len(successes),
            "score_distribution": {
                "mean": round(statistics.mean(r["score"] for r in results), 3),
                "stdev": round(
                    statistics.stdev(r["score"] for r in results)
                    if len(results) > 1 else 0, 3
                ),
                "min": round(min(r["score"] for r in results), 3),
                "max": round(max(r["score"] for r in results), 3),
            },
            "diagnosis": diagnosis,
            "sample_failures": failures[:3],
            "sample_successes": successes[:3],
        }


# --- Section: Incident Response ---

@dataclass
class IncidentAlert:
    """Alert about a potential incident with context for investigation."""
    name: str
    severity: str
    value: float
    threshold: float
    timestamp: str
    affected_percentage: float = 0.0
    category: str = ""


class IncidentResponder:
    """
    Handle incidents systematically with triage, mitigation, and investigation.

    Follows the incident response flow:
    1. Detect and Alert
    2. Triage: Assess Impact
    3. Classify: What Type of Failure?
    4. Mitigate: Stop the Bleeding
    5. Investigate: Find Root Cause
    6. Fix and Verify
    """

    INCIDENT_CATEGORIES = {
        "model_side": {
            "description": "Provider outage, model update, rate limiting",
            "first_steps": ["Check provider status page", "Try backup model"],
        },
        "context_side": {
            "description": "Retrieval failure, assembly bug",
            "first_steps": ["Check retrieval metrics", "Review recent context changes"],
        },
        "data_side": {
            "description": "Corrupted embeddings, stale knowledge base",
            "first_steps": ["Check data freshness", "Verify embedding integrity"],
        },
        "infrastructure": {
            "description": "Network, database, cache failures",
            "first_steps": ["Check service health dashboards"],
        },
        "security": {
            "description": "Prompt injection, abuse patterns",
            "first_steps": ["Check for suspicious input patterns", "Enable enhanced logging"],
        },
    }

    MITIGATIONS = {
        "quality_degradation": [
            "Disable complex features (RAG, multi-agent)",
            "Switch to simpler, more reliable model",
            "Enable aggressive response caching",
        ],
        "latency_spike": [
            "Enable request caching for common queries",
            "Reduce context size to minimum viable",
            "Switch to faster model variant",
        ],
        "rate_limit_errors": [
            "Reduce concurrent request limit",
            "Enable exponential backoff with jitter",
            "Queue non-urgent requests",
        ],
        "cost_spike": [
            "Set hard token budget per request",
            "Disable tools that generate large outputs",
            "Enable token-aware context trimming",
        ],
    }

    def triage(self, alert: IncidentAlert) -> Dict[str, Any]:
        """
        Assess incident impact and determine urgency.

        Example output:
            {"severity": "CRITICAL", "affected": "18%", "trending": "worsening",
             "category": "context_side", "recommended_actions": [...]}
        """
        return {
            "alert_name": alert.name,
            "severity": alert.severity,
            "current_value": alert.value,
            "threshold": alert.threshold,
            "affected_percentage": f"{alert.affected_percentage:.0%}",
            "start_time": alert.timestamp,
            "category": alert.category,
            "recommended_actions": self.INCIDENT_CATEGORIES.get(
                alert.category, {}
            ).get("first_steps", ["Check logs and dashboards"]),
        }

    def mitigate(self, incident_type: str) -> List[str]:
        """Get immediate mitigation actions for an incident type."""
        return self.MITIGATIONS.get(incident_type, ["Check logs and dashboards"])

    def investigate(self, request_ids: List[str],
                    snapshot_store: ContextSnapshotStore) -> Dict[str, Any]:
        """
        Investigate incident using pipeline investigator on affected requests.
        """
        investigator = PipelineInvestigator()
        detector = FailurePatternDetector()
        all_findings = []
        all_patterns = []

        for rid in request_ids:
            snapshot = snapshot_store.load(rid)
            if snapshot:
                investigation = investigator.investigate(rid, snapshot)
                if investigation["findings"]:
                    all_findings.extend(investigation["findings"])

                patterns = detector.detect(snapshot)
                all_patterns.extend(patterns)

        # Aggregate findings by stage
        stage_counts = defaultdict(int)
        for finding in all_findings:
            stage_counts[finding["stage"]] += 1

        return {
            "requests_investigated": len(request_ids),
            "total_anomalies": len(all_findings),
            "anomalies_by_stage": dict(stage_counts),
            "detected_patterns": all_patterns,
            "most_common_stage": max(stage_counts, key=stage_counts.get) if stage_counts else "none",
            "next_steps": self._recommend_next_steps(stage_counts, all_patterns),
        }

    @staticmethod
    def _recommend_next_steps(stage_counts: dict, patterns: list) -> List[str]:
        """Generate investigation recommendations."""
        steps = []
        if "context_retrieval" in stage_counts:
            steps.append("Check knowledge base for recent changes or corruption")
        if "model_inference" in stage_counts:
            steps.append("Check model provider status and API health")
        if any(p.get("pattern") == "Token Usage Anomaly" for p in patterns):
            steps.append("Investigate possible prompt injection in recent requests")
        if not steps:
            steps.append("Review quality evaluation criteria for false positives")
        return steps


# --- Section: Usage Examples ---

if __name__ == "__main__":
    print("=" * 70)
    print("Context Engineering - Chapter 13: Debugging & Observability Examples")
    print("=" * 70)

    # Example 1: Structured Logging
    print("\n1. STRUCTURED LOGGING")
    print("-" * 40)
    logger = StructuredLogger("codebaseai")
    logger.info("request_started", request_id="abc123", query_length=50)
    logger.info("retrieval_complete", request_id="abc123", doc_count=5, top_score=0.92)
    logger.info("inference_complete", request_id="abc123", output_tokens=142, latency_ms=1245)
    recent = logger.get_recent_logs(3)
    for log in recent:
        print(f"   [{log['level']}] {log['event']} | request_id={log.get('request_id', 'N/A')}")
    print(f"   Total log entries: {len(logger._log_buffer)}")

    # Example 2: Distributed Tracing
    print("\n2. DISTRIBUTED TRACING")
    print("-" * 40)
    tracer = DistributedTracer("codebaseai")
    root_span = tracer.start_span("query", "req_123")

    retrieve_span = tracer.start_child_span(root_span, "retrieve")
    time.sleep(0.05)
    retrieve_span.set_attribute("docs_retrieved", 5)
    retrieve_span.set_attribute("top_score", 0.92)
    retrieve_span.end()

    assemble_span = tracer.start_child_span(root_span, "assemble")
    time.sleep(0.01)
    assemble_span.set_attribute("total_tokens", 3200)
    assemble_span.end()

    inference_span = tracer.start_child_span(root_span, "inference")
    time.sleep(0.08)
    inference_span.set_attribute("gen_ai.request.model", "claude-3-sonnet")
    inference_span.set_attribute("gen_ai.usage.output_tokens", 142)
    inference_span.end()

    root_span.end()
    print("   Trace tree:")
    tracer.print_trace_tree()

    # Example 3: Context Snapshots
    print("\n3. CONTEXT SNAPSHOTS (Deterministic Replay)")
    print("-" * 40)
    store = ContextSnapshotStore(retention_days=7)
    store.save("req_123", {
        "question": "What does UserService do?",
        "retrieved_docs": ["user_service.py", "auth_handler.py"],
        "prompt_tokens": 1500,
        "model": "claude-3-sonnet",
        "temperature": 0.3,
    })
    loaded = store.load("req_123")
    print(f"   Snapshot for req_123: question='{loaded['question']}'")
    print(f"   Content hash: {loaded['content_hash']}")
    stats = store.get_storage_stats()
    print(f"   Storage: {stats['total_snapshots']} snapshots, ~{stats['estimated_bytes']} bytes")

    # Example 4: Metrics Collection
    print("\n4. METRICS COLLECTION")
    print("-" * 40)
    metrics = MetricsCollector("codebaseai")
    # Simulate some requests
    for _ in range(100):
        metrics.increment("requests_total", status="success")
        metrics.histogram("request_duration_ms", random.gauss(1200, 300))
        metrics.histogram("quality_score", random.gauss(0.78, 0.1))
        metrics.histogram("context_tokens", random.gauss(3500, 800))
    for _ in range(5):
        metrics.increment("requests_total", status="error")

    print(f"   Total requests: {metrics.get_counter('requests_total')}")
    latency = metrics.get_histogram_stats("request_duration_ms")
    print(f"   Latency: mean={latency['mean']:.0f}ms, p95={latency['p95']:.0f}ms, p99={latency['p99']:.0f}ms")
    quality = metrics.get_histogram_stats("quality_score")
    print(f"   Quality: mean={quality['mean']:.2f}, stdev={quality['stdev']:.2f}")
    tokens = metrics.get_histogram_stats("context_tokens")
    print(f"   Tokens: mean={tokens['mean']:.0f}, max={tokens['max']:.0f}")

    # Example 5: Alert System
    print("\n5. ALERT SYSTEM")
    print("-" * 40)
    alert_mgr = AlertManager(metrics=metrics, logger=logger)

    # Add rules
    alert_mgr.add_rule(AlertRule(
        name="quality_degradation",
        metric_name="quality_score",
        condition="below_threshold",
        threshold=0.65,
        severity="critical",
        description="Quality score p50 below acceptable threshold",
    ))
    alert_mgr.add_rule(AlertRule(
        name="latency_spike",
        metric_name="request_duration_ms",
        condition="above_threshold",
        threshold=5000,
        severity="warning",
        description="Request latency exceeds 5 second SLA",
    ))
    alert_mgr.add_rule(AlertRule(
        name="token_anomaly",
        metric_name="context_tokens",
        dynamic=True,
        stddev_multiplier=3.0,
        condition="above_threshold",
        severity="warning",
        description="Token usage anomaly (>3 std devs above mean)",
    ))

    alerts = alert_mgr.check_alerts()
    print(f"   Rules configured: {len(alert_mgr.rules)}")
    print(f"   Alerts fired: {len(alerts)}")
    for alert in alerts:
        print(f"   [{alert.severity.upper()}] {alert.rule_name}: "
              f"value={alert.current_value}, threshold={alert.threshold}")
    summary = alert_mgr.get_alert_summary()
    print(f"   Suppression rate: {summary['suppression_rate']:.0%}")

    # Example 6: Failure Pattern Detection
    print("\n6. FAILURE PATTERN DETECTION")
    print("-" * 40)
    detector = FailurePatternDetector()

    # Simulate a problematic request snapshot
    bad_snapshot = {
        "context_retrieval": {"top_score": 0.32, "result_count": 3, "latency_ms": 450},
        "context_assembly": {"total_tokens": 95000, "token_limit": 100000},
        "model_inference": {"finish_reason": "stop", "latency_ms": 2100, "input_tokens": 95000},
    }
    patterns = detector.detect(bad_snapshot)
    print(f"   Detected {len(patterns)} potential issues:")
    for p in patterns:
        print(f"   - {p['pattern']} (confidence: {p['confidence']:.0%})")
        print(f"     Evidence: {p['evidence']}")

    # Example 7: Pipeline Investigation
    print("\n7. PIPELINE INVESTIGATION")
    print("-" * 40)
    investigator = PipelineInvestigator()
    report = investigator.investigate("req_456", bad_snapshot)
    print(f"   Stages checked: {report['stages_checked']}")
    print(f"   Anomalies found: {len(report['findings'])}")
    print(f"   Likely root cause: {report['likely_root_cause']}")
    print(f"   Recommendation: {report['recommendation']}")

    # Example 8: Drift Detection
    print("\n8. DRIFT DETECTION")
    print("-" * 40)
    drift_detector = DriftDetector(similarity_threshold=0.85)

    # Record baselines
    drift_detector.record_baseline("q1",
        "The UserService class handles authentication and user profile management. "
        "It exposes create_user(), authenticate(), and get_profile() methods.")
    drift_detector.record_baseline("q2",
        "To handle errors, wrap API calls in try-except blocks and log failures "
        "with structured logging including the request ID for correlation.")

    # Check current responses (simulating slight model drift)
    drift_report = drift_detector.check_drift_batch({
        "q1": "The UserService handles authentication and user profiles. "
              "Key methods: create_user(), authenticate(), get_profile().",
        "q2": "Error handling should use try-catch blocks with comprehensive logging. "
              "Always include request IDs for debugging and correlation across services.",
    })
    print(f"   Queries tested: {drift_report['queries_tested']}")
    print(f"   Drifts detected: {drift_report['drifts_detected']}")
    print(f"   Drift rate: {drift_report['drift_rate']:.0%}")
    print(f"   Average similarity: {drift_report['avg_similarity']:.2f}")

    # Example 9: Intermittent Failure Analysis
    print("\n9. INTERMITTENT FAILURE ANALYSIS")
    print("-" * 40)
    analyzer = IntermittentFailureAnalyzer()

    # Simulate a function that fails ~20% of the time
    def mock_query():
        return {"text": "Sample response", "score": random.gauss(0.78, 0.15)}

    def mock_quality(response):
        return max(0, min(1, response["score"]))

    analysis = analyzer.analyze(mock_query, mock_quality, n_trials=50, quality_threshold=0.7)
    print(f"   Trials: {analysis['total_trials']}")
    print(f"   Failure rate: {analysis['failure_rate']:.0%}")
    print(f"   Score distribution: mean={analysis['score_distribution']['mean']:.2f}, "
          f"stdev={analysis['score_distribution']['stdev']:.2f}")
    print(f"   Diagnosis: {analysis['diagnosis']}")

    # Example 10: Full Observability Stack Integration
    print("\n10. FULL OBSERVABILITY STACK")
    print("-" * 40)
    obs = AIObservabilityStack("codebaseai", config={"snapshot_retention_days": 7})

    with obs.start_request("req_integration_test") as request:
        # Simulate a request lifecycle
        request.record_decision("routing", "rag_pipeline", "query contains code reference")

        retrieve_span = request.stage("retrieve")
        time.sleep(0.02)
        retrieve_span.set_attribute("docs_retrieved", 5)
        retrieve_span.end()

        request.save_context({
            "question": "How does authentication work?",
            "retrieved_docs": 5,
            "prompt_tokens": 2400,
            "model": "claude-3-sonnet",
        })

        inference_span = request.stage("inference")
        time.sleep(0.05)
        inference_span.set_attribute("gen_ai.usage.output_tokens", 200)
        inference_span.end()

    print(f"   Request completed successfully")
    print(f"   Metrics: {obs.metrics.get_counter('requests_succeeded')} succeeded, "
          f"{obs.metrics.get_counter('requests_failed')} failed")
    snapshot = obs.context_store.load("req_integration_test")
    print(f"   Snapshot saved: {snapshot is not None}")
    print(f"   Decisions recorded: {len(request.decisions)}")

    # Example 11: Incident Response
    print("\n11. INCIDENT RESPONSE")
    print("-" * 40)
    responder = IncidentResponder()

    alert = IncidentAlert(
        name="quality_score_p50_low",
        severity="CRITICAL",
        value=0.62,
        threshold=0.75,
        timestamp="2026-01-15T02:47:00Z",
        affected_percentage=0.18,
        category="context_side",
    )

    triage = responder.triage(alert)
    print(f"   Severity: {triage['severity']}")
    print(f"   Affected: {triage['affected_percentage']}")
    print(f"   Category: {triage['category']}")
    print(f"   Recommended: {triage['recommended_actions']}")

    mitigations = responder.mitigate("quality_degradation")
    print(f"   Mitigations: {mitigations}")

    print("\n" + "=" * 70)
    print("All 11 examples completed successfully.")
    print("=" * 70)
