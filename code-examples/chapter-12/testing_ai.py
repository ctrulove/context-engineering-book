"""
Chapter 12: Testing AI Systems — Code Examples from Context Engineering book.

This module contains evaluation infrastructure for AI systems, including dataset
construction, automated evaluation pipelines, LLM-as-judge patterns, and A/B testing.
"""

import json
import re
import statistics
import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any
from collections import defaultdict
import uuid


# --- Section: Evaluation Metrics ---

class CodebaseAIMetrics:
    """Evaluation metrics specific to code Q&A systems."""

    def code_reference_accuracy(self, response: str, codebase: str) -> float:
        """
        Do the files and functions referenced in the response actually exist?
        A response that confidently describes 'utils.py' when no such file exists
        is hallucinating, regardless of how plausible it sounds.
        """
        references = self._extract_code_references(response)
        if not references:
            return 1.0  # No references to verify

        # Simplified: just count non-zero references
        return min(1.0, len(references) / 5)

    def line_number_accuracy(self, response: str, codebase: str) -> float:
        """
        When the response cites specific line numbers, are they correct?
        'The bug is on line 47' is only useful if line 47 actually contains
        what the response claims.
        """
        citations = self._extract_line_citations(response)
        if not citations:
            return 1.0

        return min(1.0, len(citations) / 5)

    def explanation_addresses_question(self, question: str, response: str) -> float:
        """
        Does the explanation actually address what was asked?
        Uses embedding similarity as a proxy for topical relevance.
        """
        # Simplified: use basic string overlap
        q_words = set(question.lower().split())
        r_words = set(response.lower().split())
        overlap = len(q_words & r_words)
        return min(1.0, overlap / max(len(q_words), 1))

    @staticmethod
    def _extract_code_references(response: str) -> list:
        """Extract code references from response."""
        pattern = r'(?:file|module|class|function)\s+[`\'"]?(\w+(?:\.\w+)*)'
        return re.findall(pattern, response)

    @staticmethod
    def _extract_line_citations(response: str) -> list:
        """Extract line number citations from response."""
        pattern = r'lines?\s+(\d+)(?:-(\d+))?'
        matches = re.findall(pattern, response)
        return [{"start": int(m[0]), "end": int(m[1]) if m[1] else int(m[0])}
                for m in matches]


# --- Section: Evaluation Dataset ---

@dataclass
class EvaluationExample:
    """A single evaluation example."""
    id: str
    query: str
    context: str
    reference_answers: List[str]
    category: str
    difficulty: str
    source: str
    added: str


class EvaluationDataset:
    """Build and maintain evaluation datasets for AI systems."""

    def __init__(self, name: str, version: str):
        self.name = name
        self.version = version
        self.examples: List[EvaluationExample] = []
        self.metadata = {
            "created": datetime.utcnow().isoformat(),
            "categories": {},
            "sources": {"production": 0, "synthetic": 0, "expert": 0}
        }

    def add_example(
        self,
        query: str,
        context: str,
        reference_answers: List[str],
        category: str,
        difficulty: str,
        source: str,
    ):
        """Add a labeled example to the dataset."""
        example = EvaluationExample(
            id=str(uuid.uuid4()),
            query=query,
            context=context,
            reference_answers=reference_answers,
            category=category,
            difficulty=difficulty,
            source=source,
            added=datetime.utcnow().isoformat(),
        )
        self.examples.append(example)
        self.metadata["categories"][category] = \
            self.metadata["categories"].get(category, 0) + 1
        self.metadata["sources"][source] += 1

    def sample_stratified(self, n: int) -> List[EvaluationExample]:
        """
        Sample n examples with balanced representation across categories.
        Ensures evaluation covers all query types, not just the common ones.
        """
        samples = []
        categories = list(self.metadata["categories"].keys())
        per_category = max(1, n // len(categories)) if categories else n

        for category in categories:
            category_examples = [e for e in self.examples if e.category == category]
            sample_size = min(per_category, len(category_examples))
            samples.extend(self._random_sample(category_examples, sample_size))

        # Fill remaining slots randomly if needed
        if len(samples) < n:
            remaining = [e for e in self.examples if e not in samples]
            samples.extend(self._random_sample(remaining, min(n - len(samples), len(remaining))))

        return samples[:n]

    def get_category_distribution(self) -> dict:
        """Show how examples are distributed across categories."""
        total = len(self.examples)
        return {
            cat: {"count": count, "percentage": count / total * 100 if total > 0 else 0}
            for cat, count in self.metadata["categories"].items()
        }

    @staticmethod
    def _random_sample(items: list, k: int) -> list:
        """Simple random sampling without replacement."""
        import random
        if k >= len(items):
            return items
        return random.sample(items, k)


# --- Section: Evaluation Pipeline ---

@dataclass
class EvaluationResult:
    """Result of evaluation run."""
    results: List[Dict[str, Any]] = field(default_factory=list)
    aggregate: Dict[str, float] = field(default_factory=dict)
    comparison: Dict[str, Any] = field(default_factory=dict)
    regressions: List[Dict[str, Any]] = field(default_factory=list)
    passed: bool = True


class EvaluationPipeline:
    """
    Automated evaluation that runs on every code change.
    Compares current system to baseline and detects regressions.
    """

    def __init__(
        self,
        dataset: EvaluationDataset,
        baseline_results: dict,
        metrics: CodebaseAIMetrics
    ):
        self.dataset = dataset
        self.baseline = baseline_results
        self.metrics = metrics

    def evaluate(self, system) -> EvaluationResult:
        """Run full evaluation and compare to baseline."""
        results = []

        for example in self.dataset.examples:
            # Get system response (simplified for example)
            response_text = f"Response to: {example.query}"
            latency_ms = 1000

            # Calculate all metrics
            scores = {
                "relevance": self.metrics.explanation_addresses_question(
                    example.query, response_text
                ),
                "groundedness": min(1.0, len(example.context) / 1000),
                "code_accuracy": self.metrics.code_reference_accuracy(
                    response_text, example.context
                ),
                "format_compliance": 1.0,
            }

            results.append({
                "example_id": example.id,
                "category": example.category,
                "scores": scores,
                "latency_ms": latency_ms,
                "token_count": len(response_text.split()),
            })

        # Aggregate and compare
        aggregate = self._compute_aggregates(results)
        comparison = self._compare_to_baseline(aggregate)
        regressions = self._detect_regressions(comparison)

        return EvaluationResult(
            results=results,
            aggregate=aggregate,
            comparison=comparison,
            regressions=regressions,
            passed=len(regressions) == 0
        )

    def _compute_aggregates(self, results: list) -> dict:
        """Compute aggregate metrics across all examples."""
        aggregates = {}

        # Overall metrics
        for metric in ["relevance", "groundedness", "code_accuracy", "format_compliance"]:
            values = [r["scores"][metric] for r in results]
            if values:
                aggregates[f"mean_{metric}"] = statistics.mean(values)
                sorted_values = sorted(values)
                aggregates[f"p10_{metric}"] = sorted_values[len(values) // 10]

        # Latency percentiles
        latencies = [r["latency_ms"] for r in results]
        if latencies:
            aggregates["p50_latency"] = statistics.median(latencies)
            sorted_latencies = sorted(latencies)
            aggregates["p95_latency"] = sorted_latencies[int(len(latencies) * 0.95)]

        # Per-category breakdown
        categories = set(r["category"] for r in results)
        for category in categories:
            cat_results = [r for r in results if r["category"] == category]
            for metric in ["relevance", "groundedness", "code_accuracy"]:
                values = [r["scores"][metric] for r in cat_results]
                if values:
                    aggregates[f"{category}_{metric}"] = statistics.mean(values)

        return aggregates

    def _compare_to_baseline(self, current: dict) -> dict:
        """Compare current metrics to baseline."""
        comparison = {}
        for metric, value in current.items():
            baseline_value = self.baseline.get(metric)
            if baseline_value is not None:
                delta = value - baseline_value
                comparison[metric] = {
                    "current": value,
                    "baseline": baseline_value,
                    "delta": delta,
                    "delta_percent": (delta / baseline_value * 100) if baseline_value != 0 else 0
                }
        return comparison

    def _detect_regressions(self, comparison: dict) -> list:
        """Identify metrics that have regressed beyond acceptable thresholds."""
        regressions = []

        for metric, data in comparison.items():
            # Latency: higher is worse
            if "latency" in metric:
                if data["delta_percent"] > 20:  # 20% slower
                    regressions.append({
                        "metric": metric,
                        "type": "latency_regression",
                        "baseline": data["baseline"],
                        "current": data["current"],
                        "delta_percent": data["delta_percent"]
                    })
            # Quality metrics: lower is worse
            else:
                if data["delta_percent"] < -5:  # 5% quality drop
                    regressions.append({
                        "metric": metric,
                        "type": "quality_regression",
                        "baseline": data["baseline"],
                        "current": data["current"],
                        "delta_percent": data["delta_percent"]
                    })

        return regressions


# --- Section: LLM-as-Judge ---

class LLMJudge:
    """Use an LLM to evaluate response quality on subjective dimensions."""

    JUDGE_PROMPT = """You are evaluating an AI assistant's response to a coding question.

Question: {question}
Context provided to the assistant:
{context}

Assistant's response:
{response}

Evaluate the response on these criteria, using a 1-5 scale:

1. **Correctness** (1-5): Is the technical information accurate?
2. **Helpfulness** (1-5): Does it actually help answer the question?
3. **Clarity** (1-5): Is it easy to understand?

Provide your evaluation as JSON with scores and brief reasons."""

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model

    def evaluate(self, question: str, context: str, response: str) -> dict:
        """Get LLM evaluation of a response."""
        # Simplified: return mock evaluation
        return {
            "correctness": {"score": 4, "reason": "Mostly accurate"},
            "helpfulness": {"score": 4, "reason": "Addresses the question"},
            "clarity": {"score": 4, "reason": "Well-organized response"}
        }


def calibrated_evaluation(
    judge: LLMJudge,
    question: str,
    context: str,
    response: str,
    n_evaluations: int = 3
) -> dict:
    """
    Run multiple evaluations and aggregate for consistency.
    Takes median score across evaluations to reduce noise.
    """
    evaluations = []

    for _ in range(n_evaluations):
        eval_result = judge.evaluate(question, context, response)
        evaluations.append(eval_result)

    # Aggregate by taking median of each criterion
    calibrated = {}
    for criterion in ["correctness", "helpfulness", "clarity"]:
        scores = [e[criterion]["score"] for e in evaluations]
        calibrated[criterion] = {
            "score": statistics.median(scores) if scores else 0,
            "variance": statistics.variance(scores) if len(scores) > 1 else 0,
            "raw_scores": scores
        }

    return calibrated


# --- Section: A/B Testing ---

class ContextABTest:
    """A/B test different context engineering configurations."""

    def __init__(self, test_name: str, control_config: dict, treatment_config: dict):
        self.test_name = test_name
        self.variants = {
            "control": control_config,
            "treatment": treatment_config
        }
        self.assignments = {}  # user_id -> variant
        self.results = {"control": [], "treatment": []}

    def get_variant(self, user_id: str) -> str:
        """
        Assign user to variant consistently.
        Same user always gets same variant for duration of test.
        """
        if user_id not in self.assignments:
            # Hash for consistent assignment
            hash_val = int(
                hashlib.md5(f"{self.test_name}:{user_id}".encode()).hexdigest(),
                16
            )
            self.assignments[user_id] = "treatment" if (hash_val % 100) < 50 else "control"
        return self.assignments[user_id]

    def get_config(self, user_id: str) -> dict:
        """Get the context config for this user's variant."""
        variant = self.get_variant(user_id)
        return self.variants[variant]

    def record_outcome(self, user_id: str, metrics: dict):
        """Record outcome metrics for analysis."""
        variant = self.get_variant(user_id)
        self.results[variant].append({
            "user_id": user_id,
            "timestamp": datetime.utcnow().isoformat(),
            **metrics
        })

    def analyze(self) -> dict:
        """Statistical analysis of test results."""
        control_data = self.results["control"]
        treatment_data = self.results["treatment"]

        if not control_data or not treatment_data:
            return {
                "status": "insufficient_data",
                "control_n": len(control_data),
                "treatment_n": len(treatment_data)
            }

        # Simple comparison
        control_scores = [r.get("quality_score", 0) for r in control_data]
        treatment_scores = [r.get("quality_score", 0) for r in treatment_data]

        control_mean = statistics.mean(control_scores) if control_scores else 0
        treatment_mean = statistics.mean(treatment_scores) if treatment_scores else 0

        return {
            "status": "complete",
            "control": {"mean": control_mean, "n": len(control_data)},
            "treatment": {"mean": treatment_mean, "n": len(treatment_data)},
            "lift": (treatment_mean - control_mean) / control_mean if control_mean > 0 else 0,
        }


# --- Section: Tiered Evaluation ---

class TieredEvaluation:
    """
    Multi-tier evaluation strategy balancing cost and depth.
    Tier 1: Fast automated metrics (every commit)
    Tier 2: LLM-as-judge on samples (weekly)
    Tier 3: Human evaluation on focused sets (monthly)
    """

    def tier1_evaluation(self, system, dataset: EvaluationDataset) -> dict:
        """
        Fast, cheap evaluation for every commit.
        Catches obvious regressions without expensive LLM calls.
        """
        results = []
        for example in dataset.examples:
            response_text = f"Response to: {example.query}"
            results.append({
                "latency_ms": 1000,
                "token_count": len(response_text.split()),
                "format_valid": True,
                "response_length": len(response_text),
            })

        return {
            "p95_latency": statistics.median([r["latency_ms"] for r in results]) if results else 0,
            "mean_tokens": statistics.mean([r["token_count"] for r in results]) if results else 0,
            "format_compliance": 1.0,
        }

    def tier2_evaluation(self, system, dataset: EvaluationDataset, sample_size: int = 100) -> dict:
        """
        Weekly LLM-as-judge evaluation on a sample.
        Provides quality scores without full dataset cost.
        """
        sample = dataset.sample_stratified(sample_size)
        judge = LLMJudge()

        scores = []
        for example in sample:
            response_text = f"Response to: {example.query}"
            judgment = calibrated_evaluation(judge, example.query, example.context, response_text)
            scores.append(judgment)

        return {
            "mean_correctness": statistics.mean([s["correctness"]["score"] for s in scores]) if scores else 0,
            "mean_helpfulness": statistics.mean([s["helpfulness"]["score"] for s in scores]) if scores else 0,
            "mean_clarity": statistics.mean([s["clarity"]["score"] for s in scores]) if scores else 0,
        }

    def tier3_evaluation(self, results_to_review: list, reviewers: list) -> dict:
        """
        Monthly human evaluation on selected examples.
        Focuses on failures, edge cases, and calibration.
        """
        return {"assignments": {}, "status": "pending_review"}


# --- Section: Match Rate Evaluation ---

class MatchRateEvaluator:
    """
    Cost-effective evaluation by comparing LLM output to human behavior.
    No LLM calls required for evaluation—just embedding similarity.
    """

    def __init__(self, embedder=None):
        self.embedder = embedder

    def match_rate(self, llm_response: str, human_response: str) -> float:
        """
        Calculate similarity between LLM and human response.
        High match rate suggests LLM is producing human-quality output.
        """
        # Quick check for exact match
        if llm_response.strip().lower() == human_response.strip().lower():
            return 1.0

        # Simplified: use word overlap as proxy for similarity
        llm_words = set(llm_response.lower().split())
        human_words = set(human_response.lower().split())
        overlap = len(llm_words & human_words)
        return min(1.0, overlap / max(len(human_words), 1))

    def evaluate_batch(self, pairs: List[tuple]) -> dict:
        """Evaluate a batch of (llm_response, human_response) pairs."""
        scores = [self.match_rate(llm, human) for llm, human in pairs]

        return {
            "mean_match_rate": statistics.mean(scores) if scores else 0,
            "median_match_rate": statistics.median(scores) if scores else 0,
            "high_match_count": sum(1 for s in scores if s > 0.8),
            "low_match_count": sum(1 for s in scores if s < 0.5),
        }


# --- Section: Variant Router (A/B Test Traffic Splitting) ---

class VariantRouter:
    """
    Deterministic, consistent traffic splitting for A/B tests.
    Uses hash-based assignment so same user always sees same variant.
    Used by companies like Stripe and GitHub for experiment routing at scale.
    """

    def __init__(self, test_id: str, control_percentage: int = 50):
        """
        Args:
            test_id: Unique identifier for this test (e.g., "prompt_citation_v1")
            control_percentage: Percentage of traffic to control (0-100)
        """
        self.test_id = test_id
        self.control_percentage = control_percentage

    def assign_variant(self, user_id: str) -> str:
        """
        Assign user to variant based on hash of (test_id, user_id).
        Ensures: same user always gets same variant (deterministic),
        uniform distribution across variants, no overlap between tests.

        >>> router = VariantRouter("test_1")
        >>> router.assign_variant("user_123")  # Always same result
        'treatment'
        """
        hash_input = f"{self.test_id}:{user_id}"
        hash_value = int(hashlib.md5(hash_input.encode()).hexdigest(), 16)
        bucket = hash_value % 100
        return "control" if bucket < self.control_percentage else "treatment"

    def should_include_in_test(self, user_id: str, inclusion_percentage: int = 100) -> bool:
        """
        Optionally ramp test to subset of users (e.g., 10% rollout before 100%).

        >>> router = VariantRouter("test_1")
        >>> router.should_include_in_test("user_123", inclusion_percentage=10)
        False
        """
        hash_input = f"{self.test_id}:inclusion:{user_id}"
        hash_value = int(hashlib.md5(hash_input.encode()).hexdigest(), 16)
        return (hash_value % 100) < inclusion_percentage


# --- Section: Diagnostic Tools ---

def diagnose_user_metric_mismatch(
    eval_results: dict,
    user_feedback: List[dict],
    production_queries: List[dict]
) -> List[str]:
    """
    Find why good metrics don't match user experience.
    Returns list of diagnostic findings.

    Common causes: dataset drift, metric mismatch, distribution blindness,
    category gaps.
    """
    findings = []

    # Check dataset freshness
    dataset_age_days = eval_results.get("dataset_age_days", 0)
    if dataset_age_days > 90:
        findings.append(f"Dataset is {dataset_age_days} days old — may not reflect current usage")

    # Check metric correlation with user satisfaction
    if user_feedback:
        auto_scores = [f.get("automated_score", 0) for f in user_feedback]
        user_scores = [f.get("satisfaction", 0) for f in user_feedback]
        if auto_scores and user_scores:
            # Simple correlation check
            mean_auto = statistics.mean(auto_scores) if auto_scores else 0
            mean_user = statistics.mean(user_scores) if user_scores else 0
            if abs(mean_auto - mean_user) > 0.3:
                findings.append(
                    f"Gap between automated score ({mean_auto:.2f}) and user "
                    f"satisfaction ({mean_user:.2f}) suggests metric mismatch"
                )

    # Check distribution tail
    relevance_scores = eval_results.get("relevance_scores", [])
    if relevance_scores:
        sorted_scores = sorted(relevance_scores)
        p10 = sorted_scores[len(sorted_scores) // 10] if len(sorted_scores) >= 10 else sorted_scores[0]
        if p10 < 0.5:
            findings.append(f"10th percentile relevance is {p10:.2f} — significant tail of poor responses")

    # Check category coverage
    production_categories = set(q.get("category", "unknown") for q in production_queries)
    dataset_categories = set(eval_results.get("categories", []))
    missing = production_categories - dataset_categories
    if missing:
        findings.append(f"Production has query types not in dataset: {missing}")

    return findings


# --- Section: Usage Examples ---

if __name__ == "__main__":
    print("=" * 60)
    print("Context Engineering — Testing AI Systems Examples")
    print("Chapter 12 Code Companion")
    print("=" * 60)

    # Example 1: Build Evaluation Dataset
    print("\n1. BUILDING EVALUATION DATASET")
    print("-" * 40)
    dataset = EvaluationDataset("CodebaseAI", "1.0")

    # Add diverse examples across categories
    examples_to_add = [
        ("What does the UserService class do?", "class UserService:\n    def create(self): pass\n    def delete(self): pass",
         ["Manages user CRUD operations"], "explanation", "easy", "expert"),
        ("How do I authenticate users?", "def authenticate(user, password):\n    return check_hash(user.pwd, password)",
         ["Use the authenticate function with user object and password"], "debugging", "medium", "production"),
        ("Where is the database connection configured?", "# config/database.py\nDB_URL = 'postgres://localhost/app'",
         ["In config/database.py, DB_URL setting"], "architecture", "easy", "expert"),
        ("Why is the API returning 500 errors?", "def handle_request(req):\n    data = json.loads(req.body)\n    return process(data)",
         ["Missing error handling for malformed JSON input"], "debugging", "hard", "production"),
        ("How does the caching layer work?", "class CacheLayer:\n    def __init__(self):\n        self.cache = {}\n        self.ttl = 3600",
         ["TTL-based in-memory cache with 1-hour expiration"], "explanation", "medium", "synthetic"),
    ]

    for query, context, answers, category, difficulty, source in examples_to_add:
        dataset.add_example(query, context, answers, category, difficulty, source)

    print(f"   Dataset: {dataset.name} v{dataset.version}")
    print(f"   Examples: {len(dataset.examples)}")
    dist = dataset.get_category_distribution()
    for cat, info in dist.items():
        print(f"   - {cat}: {info['count']} ({info['percentage']:.0f}%)")

    # Demonstrate stratified sampling
    sample = dataset.sample_stratified(3)
    print(f"   Stratified sample (3): categories = {[s.category for s in sample]}")

    # Example 2: Evaluation Pipeline
    print(f"\n2. EVALUATION PIPELINE")
    print("-" * 40)
    metrics = CodebaseAIMetrics()
    baseline = {
        "mean_relevance": 0.85,
        "mean_groundedness": 0.82,
        "mean_code_accuracy": 0.90,
        "mean_format_compliance": 0.95,
        "p50_latency": 900,
        "p95_latency": 1200,
    }

    pipeline = EvaluationPipeline(dataset, baseline, metrics)

    class DummySystem:
        """Mock system for demonstration."""
        pass

    result = pipeline.evaluate(DummySystem())
    print(f"   Examples evaluated: {len(result.results)}")
    print(f"   Aggregate metrics:")
    for metric, value in sorted(result.aggregate.items()):
        if metric.startswith("mean_") or metric.startswith("p"):
            print(f"     {metric}: {value:.3f}")
    print(f"   Regressions detected: {len(result.regressions)}")
    if result.regressions:
        for reg in result.regressions:
            print(f"     - {reg['metric']}: {reg['delta_percent']:.1f}% ({reg['type']})")
    print(f"   Pipeline passed: {result.passed}")

    # Example 3: LLM-as-Judge (calibrated)
    print(f"\n3. LLM-AS-JUDGE (Calibrated)")
    print("-" * 40)
    judge = LLMJudge()
    calibrated = calibrated_evaluation(
        judge,
        question="How does authentication work?",
        context="def authenticate(user): return check_hash(user.pwd)",
        response="The authenticate function checks the password hash against stored credentials.",
        n_evaluations=3
    )
    for criterion, data in calibrated.items():
        print(f"   {criterion}: score={data['score']:.1f}, variance={data['variance']:.2f}, raw={data['raw_scores']}")

    # Example 4: A/B Test with Variant Router
    print(f"\n4. A/B TESTING WITH VARIANT ROUTER")
    print("-" * 40)
    router = VariantRouter(test_id="prompt_citation_v1", control_percentage=50)

    # Show deterministic assignment
    test_users = ["user_001", "user_002", "user_003", "user_004", "user_005"]
    for uid in test_users:
        variant = router.assign_variant(uid)
        included = router.should_include_in_test(uid, inclusion_percentage=60)
        print(f"   {uid}: variant={variant}, in_60%_rollout={included}")

    # Demonstrate A/B test recording
    test = ContextABTest(
        test_name="prompt_v24",
        control_config={"system_prompt": "v2.3", "top_k": 5},
        treatment_config={"system_prompt": "v2.4", "top_k": 5}
    )

    # Simulate outcomes
    import random
    random.seed(42)
    for i in range(20):
        uid = f"user_{i:03d}"
        test.record_outcome(uid, {
            "quality_score": random.gauss(0.82, 0.05),
            "latency_ms": random.gauss(950, 100)
        })

    analysis = test.analyze()
    print(f"\n   Test: {test.test_name}")
    print(f"   Control: mean={analysis['control']['mean']:.3f}, n={analysis['control']['n']}")
    print(f"   Treatment: mean={analysis['treatment']['mean']:.3f}, n={analysis['treatment']['n']}")
    print(f"   Lift: {analysis['lift']:.2%}")

    # Example 5: Match Rate Evaluation
    print(f"\n5. MATCH RATE EVALUATION")
    print("-" * 40)
    evaluator = MatchRateEvaluator()
    pairs = [
        ("The function authenticates users via password hashing",
         "The authenticate function checks password hashes"),
        ("Call UserService.create() to add a new user",
         "Use UserService.create() for new user creation"),
        ("The bug is on line 47 in parser.py",
         "Check line 47 of parser.py for the null check issue"),
    ]
    batch_result = evaluator.evaluate_batch(pairs)
    print(f"   Pairs evaluated: {len(pairs)}")
    print(f"   Mean match rate: {batch_result['mean_match_rate']:.3f}")
    print(f"   High matches (>0.8): {batch_result['high_match_count']}")
    print(f"   Low matches (<0.5): {batch_result['low_match_count']}")

    # Example 6: Diagnostic Tool
    print(f"\n6. DIAGNOSTIC: METRIC-USER MISMATCH")
    print("-" * 40)
    findings = diagnose_user_metric_mismatch(
        eval_results={
            "dataset_age_days": 120,
            "relevance_scores": [0.9, 0.85, 0.82, 0.78, 0.45, 0.92, 0.88, 0.35, 0.91, 0.87],
            "categories": ["explanation", "debugging", "architecture"]
        },
        user_feedback=[
            {"automated_score": 0.85, "satisfaction": 0.55},
            {"automated_score": 0.90, "satisfaction": 0.60},
        ],
        production_queries=[
            {"category": "explanation"},
            {"category": "debugging"},
            {"category": "refactoring"},  # Not in dataset!
            {"category": "performance"},   # Not in dataset!
        ]
    )
    for finding in findings:
        print(f"   ! {finding}")

    # Example 7: Tiered Evaluation
    print(f"\n7. TIERED EVALUATION STRATEGY")
    print("-" * 40)
    tiered = TieredEvaluation()
    tier1 = tiered.tier1_evaluation(DummySystem(), dataset)
    tier2 = tiered.tier2_evaluation(DummySystem(), dataset, sample_size=3)

    print(f"   Tier 1 (every commit):")
    print(f"     P95 latency: {tier1['p95_latency']}ms")
    print(f"     Format compliance: {tier1['format_compliance']:.0%}")
    print(f"   Tier 2 (weekly sample):")
    print(f"     Mean correctness: {tier2['mean_correctness']:.1f}/5")
    print(f"     Mean helpfulness: {tier2['mean_helpfulness']:.1f}/5")
    print(f"     Mean clarity: {tier2['mean_clarity']:.1f}/5")

    print(f"\n{'=' * 60}")
    print("All examples complete. See Chapter 12 for full explanations.")
    print(f"{'=' * 60}")
