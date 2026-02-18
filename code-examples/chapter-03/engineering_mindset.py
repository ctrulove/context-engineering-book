"""Chapter 3: The Engineering Mindset — Code Examples from Context Engineering book."""

import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple


# --- Section: Prompt Version Control ---

class PromptVersionControl:
    """Manage prompt versions like production code."""

    def __init__(self, prompts_dir: str):
        """Initialize prompt version control system."""
        self.prompts_dir = Path(prompts_dir)
        self.prompts_dir.mkdir(exist_ok=True)

    def save_version(self, name: str, prompt: str, metadata: dict):
        """Save a new prompt version with metadata.

        Args:
            name: Prompt name (e.g., "code_reviewer")
            prompt: The prompt text
            metadata: Dict with version, author, reason, test_results
        """
        version_data = {
            "prompt": prompt,
            "version": metadata["version"],
            "timestamp": datetime.utcnow().isoformat(),
            "author": metadata["author"],
            "reason": metadata["reason"],
            "test_results": metadata.get("test_results"),
        }

        version_file = self.prompts_dir / f"{name}_{metadata['version']}.json"
        with open(version_file, 'w') as f:
            json.dump(version_data, f, indent=2)

    def load_version(self, name: str, version: str) -> dict:
        """Load a specific prompt version.

        Args:
            name: Prompt name
            version: Version identifier (e.g., "v2.1.0")

        Returns:
            Dictionary with prompt data
        """
        version_file = self.prompts_dir / f"{name}_{version}.json"
        with open(version_file) as f:
            return json.load(f)

    def compare_versions(self, name: str, v1: str, v2: str) -> dict:
        """Compare two prompt versions.

        Args:
            name: Prompt name
            v1: First version to compare
            v2: Second version to compare

        Returns:
            Dictionary showing differences
        """
        old = self.load_version(name, v1)
        new = self.load_version(name, v2)
        return {
            "prompt_changed": old["prompt"] != new["prompt"],
            "old_reason": old.get("reason"),
            "new_reason": new.get("reason"),
            "old_author": old.get("author"),
            "new_author": new.get("author"),
        }


# --- Section: Reproducibility Tracking ---

class ReproducibilityTracking:
    """Capture everything needed to reproduce AI system behavior."""

    @staticmethod
    def what_to_track() -> Dict[str, str]:
        """Information needed for reproducibility."""
        return {
            "prompt_version": "Exact version of prompt used",
            "model_version": "Which model served the request",
            "full_context": "Complete context window contents",
            "configuration": "Temperature, max_tokens, top_p, etc.",
            "timestamp": "When the request happened"
        }

    @staticmethod
    def reproducibility_checklist() -> List[str]:
        """Verification items for reproducible systems."""
        return [
            "Prompts are versioned with semantic versioning",
            "Model versions are tracked per request",
            "Configuration is logged with every request",
            "Timestamps enable correlation with system events",
            "Request IDs tie all data together"
        ]


# --- Section: Systematic Debugging ---

class SystematicDebuggingProcess:
    """The engineering approach to debugging AI systems."""

    @staticmethod
    def step_1_observe() -> str:
        """What exactly is happening?"""
        return """Be precise. Not "it's broken" but specifically:
        "For queries about X, the model returns Y instead of Z."
        Look at the actual logs and outputs."""

    @staticmethod
    def step_2_quantify() -> str:
        """How bad is it? What's the scope?"""
        return """Measure the problem:
        - What percentage of requests are affected?
        - Is it getting worse over time?
        - Has it always been this way?
        - Are there specific patterns?"""

    @staticmethod
    def step_3_isolate_trigger() -> str:
        """Which inputs trigger the problem?"""
        return """Find the pattern:
        - Is it specific query types?
        - Certain users or contexts?
        - Long conversations?
        - Particular topics or code patterns?"""

    @staticmethod
    def step_4_form_hypothesis() -> str:
        """What do you think is causing this?"""
        return """Based on observations, form a testable hypothesis:
        - Context rot from long conversations?
        - Position effects burying important info?
        - Recent prompt change?
        - Model update?
        - Missing context?"""

    @staticmethod
    def step_5_test_hypothesis() -> str:
        """Design an experiment to test your theory."""
        return """Create a test that would confirm or refute the hypothesis:
        - If context rot: test with shorter context
        - If position effects: test with repeated info
        - If prompt change: test with previous version
        - If missing context: add it and measure impact"""

    @staticmethod
    def step_6_apply_minimal_fix() -> str:
        """Make the smallest change that fixes the root cause."""
        return """Don't rewrite everything. Make targeted changes:
        - Easier to verify
        - Safer to deploy
        - Better for understanding what worked"""

    @staticmethod
    def step_7_verify_and_monitor() -> str:
        """Confirm the fix worked without breaking other things."""
        return """Verify and prevent regression:
        - Confirm the fix resolves the issue
        - Monitor for new problems
        - Add regression test case
        - Document the lesson learned"""


# --- Section: Change One Thing at a Time ---

class ChangeOneThingRule:
    """The most important debugging rule."""

    @staticmethod
    def why_its_important() -> str:
        """Why change isolation matters."""
        return """When you change multiple variables simultaneously, you lose
        accountability. If you update the prompt AND change temperature AND
        add more context AND switch models, and quality improves, which
        change was responsible?

        You can't know. You might have made one huge improvement and another
        that hurt a little. The net improvement masks the problems hidden
        inside.

        Change one thing. Measure. Then change the next thing."""

    @staticmethod
    def isolation_procedure() -> List[str]:
        """How to properly isolate changes."""
        return [
            "1. Establish baseline metrics with current system",
            "2. Change one variable only",
            "3. Run same test suite, measure impact",
            "4. If helpful, keep the change",
            "5. If not, revert it",
            "6. Move to next variable"
        ]


# --- Section: Binary Search for Prompt Problems ---

def binary_search_prompt_issue(prompt: str, test_cases: list) -> list:
    """Isolate which part of a prompt is causing problems.

    Args:
        prompt: The prompt to debug
        test_cases: List of test cases with expected results

    Returns:
        List of problematic sections
    """
    # Split prompt into sections
    sections = split_into_sections(prompt)

    results = {}
    baseline = evaluate(prompt, test_cases)

    for section_name in sections:
        # Test with this section removed
        modified = remove_section(prompt, section_name)
        score = evaluate(modified, test_cases)
        results[section_name] = score

    # If removing a section improves score, that section is problematic
    problems = [
        section for section, score in results.items()
        if score > baseline * 1.05  # >5% improvement when removed
    ]

    return problems


def split_into_sections(prompt: str) -> Dict[str, str]:
    """Split a prompt into logical sections by detecting markdown-style headers.

    Recognizes common prompt patterns:
    - Markdown headers (## Section Name)
    - XML-style tags (<role>, <task>, etc.)
    - Labeled blocks (Role:, Task:, Format:, Constraints:)

    Returns a dict mapping section names to their content.
    """
    import re

    sections: Dict[str, str] = {}

    # Strategy 1: Split on markdown headers (## Header)
    header_pattern = re.compile(r'^#{1,3}\s+(.+)$', re.MULTILINE)
    headers = list(header_pattern.finditer(prompt))

    if headers:
        for i, match in enumerate(headers):
            name = match.group(1).strip().lower()
            start = match.end()
            end = headers[i + 1].start() if i + 1 < len(headers) else len(prompt)
            sections[name] = prompt[start:end].strip()
        return sections

    # Strategy 2: Split on labeled blocks (Role: ..., Task: ...)
    label_pattern = re.compile(r'^([A-Z][a-zA-Z\s]+):\s*\n', re.MULTILINE)
    labels = list(label_pattern.finditer(prompt))

    if labels:
        for i, match in enumerate(labels):
            name = match.group(1).strip().lower()
            start = match.end()
            end = labels[i + 1].start() if i + 1 < len(labels) else len(prompt)
            sections[name] = prompt[start:end].strip()
        return sections

    # Strategy 3: Split on double newlines as paragraph-level sections
    paragraphs = [p.strip() for p in prompt.split("\n\n") if p.strip()]
    for i, para in enumerate(paragraphs):
        sections[f"section_{i+1}"] = para

    return sections


def remove_section(prompt: str, section_name: str) -> str:
    """Remove a named section from the prompt.

    Uses split_into_sections to identify the section boundaries,
    then reconstructs the prompt without the target section.
    """
    sections = split_into_sections(prompt)
    if section_name not in sections:
        return prompt

    # Rebuild without the target section
    remaining = {k: v for k, v in sections.items() if k != section_name}
    return "\n\n".join(remaining.values())


def evaluate(prompt: str, test_cases: list) -> float:
    """Evaluate prompt quality on test cases using keyword matching.

    Each test case is a dict with 'input' and 'expected_keywords' (list of
    strings that should appear in a good response). Without an LLM call,
    we simulate evaluation by checking if the prompt's instructions align
    with the expected outputs.

    For production evaluation with actual LLM calls, see Chapter 12's
    LLM-as-Judge pattern and the evaluation framework in code-examples/chapter-12/.

    Args:
        prompt: The system prompt to evaluate
        test_cases: List of dicts with 'input' and 'expected_keywords'

    Returns:
        Score between 0.0 and 1.0
    """
    if not test_cases:
        return 0.0

    prompt_lower = prompt.lower()
    scores = []

    for case in test_cases:
        expected = case.get("expected_keywords", [])
        if not expected:
            scores.append(0.5)  # Neutral if no expected keywords
            continue

        # Check how many expected keywords/concepts appear in the prompt
        matches = sum(1 for kw in expected if kw.lower() in prompt_lower)
        scores.append(matches / len(expected))

    return sum(scores) / len(scores)


# --- Section: Debugging Diary Example ---

class DebuggingDiaryExample:
    """A worked example: debugging a customer support bot."""

    @staticmethod
    def symptom() -> str:
        """The Problem: Bot gives wrong refund policy answers."""
        return """Customer support bot says "no refunds after 30 days"
        when the actual policy is 60 days."""

    @staticmethod
    def day_1_observation() -> Dict:
        """Day 1: Observe before fixing."""
        return {
            "action": "Check the logs for requests that gave wrong answers",
            "finding": "Request showed: input_tokens: 145,231",
            "concern": "We're at 72% of 200K context window (145K/200K)",
            "observation": "Long conversation (47 messages) in same request"
        }

    @staticmethod
    def day_2_quantify() -> Dict:
        """Day 2: Quantify the problem."""
        return {
            "query": """SELECT conversation_length, error_rate FROM requests
                       WHERE topic = 'refund_policy'""",
            "short_conversations": {
                "messages": "≤20",
                "error_rate": "4%",
                "avg_tokens": "45K"
            },
            "long_conversations": {
                "messages": ">20",
                "error_rate": "23%",
                "avg_tokens": "128K"
            },
            "insight": "Long conversations have 6x the error rate"
        }

    @staticmethod
    def day_3_hypothesis() -> Dict:
        """Day 3: Form and test hypothesis."""
        return {
            "hypothesis": "Context rot is causing model to miss policy info",
            "reasoning": "System prompt is at beginning, but after 140K tokens of conversation history, the policy is in 'lost in middle' zone",
            "test": "Repeat policy just before user question in long conversations",
            "result": "Error rate drops from 23% to 6% with repetition"
        }

    @staticmethod
    def day_4_fix() -> str:
        """Day 4: Implement targeted fix."""
        return """
def _build_context(self, question, history):
    # For long conversations, repeat key policies near the question
    if len(history) > 20:
        policy_reminder = self._get_key_policies_summary()
        question = f"{policy_reminder}\\n\\nUser question: {question}"
    return question
"""

    @staticmethod
    def day_5_verify() -> Dict:
        """Day 5: Verify and monitor."""
        return {
            "error_rate_refund_policy": "4.2% (down from 23%)",
            "error_rate_other_topics": "No increase (no regression)",
            "avg_tokens_long_conversations": "65K (down 49%)",
            "action": "Add regression test for 'refund policy question after 30+ messages'"
        }

    @staticmethod
    def what_made_it_work() -> List[str]:
        """Why this approach worked."""
        return [
            "1. Observed - checked logs to see what actually happened",
            "2. Quantified - found the pattern (long = high error)",
            "3. Hypothesized - context rot was diluting critical info",
            "4. Tested - verified with controlled experiment",
            "5. Fixed - made targeted change addressing root cause",
            "6. Verified - confirmed fix without creating regressions"
        ]


# --- Section: Testing AI Systems ---

class TestingAISystems:
    """The engineering approach to AI testing."""

    @staticmethod
    def fundamental_difference() -> str:
        """How AI testing differs from traditional testing."""
        return """Traditional: "Does this work?" → pass/fail
        AI Testing: "How well does this work, on what percentage of inputs?"

        Your system doesn't work or not work—it works with some quality
        level, on some percentage of inputs, for some definition of 'good'."""

    @staticmethod
    def what_makes_testing_possible() -> List[str]:
        """Key practices for testable AI systems."""
        return [
            "Build regression test suite from real examples",
            "Start with known failures",
            "Define expected behavior for each test",
            "Run suite before every deployment",
            "When test fails, investigate (don't deploy)",
            "When you fix a bug, add test to prevent regression",
            "Test suite grows from your failures"
        ]

    @staticmethod
    def testing_principle() -> str:
        """The core principle."""
        return """If you're changing your system without measuring whether
        you made it better or worse, you're not engineering—you're gambling."""


# --- Section: Engineered CodebaseAI ---

class EngineeredCodebaseAI:
    """CodebaseAI with production engineering practices (v0.3)."""

    VERSION = "0.3.0"
    PROMPT_VERSION = "v1.0.0"

    def __init__(self, config=None, prompts_dir="prompts", logs_dir="logs"):
        """Initialize CodebaseAI with engineering infrastructure."""
        self.config = config or {}
        self.prompts_dir = Path(prompts_dir)
        self.prompts_dir.mkdir(exist_ok=True)
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(exist_ok=True)

        self._setup_logging()
        self.logger = self._get_logger()

    def _setup_logging(self):
        """Set up structured logging for the system."""
        log_file = self.logs_dir / f"codebaseai_{datetime.now().strftime('%Y%m%d')}.jsonl"

        handler = logging.FileHandler(log_file)
        handler.setFormatter(logging.Formatter('%(message)s'))

        self.log_handler = handler

    def _get_logger(self) -> logging.Logger:
        """Get configured logger."""
        logger = logging.getLogger('CodebaseAI')
        logger.addHandler(self.log_handler)
        logger.setLevel(logging.INFO)
        return logger

    def ask(self, question: str, code: str = None,
            conversation_history: list = None) -> dict:
        """Ask a question with full observability.

        Args:
            question: User's question
            code: Optional code to analyze
            conversation_history: Optional conversation history

        Returns:
            Response with full reproducibility data
        """
        import uuid
        request_id = str(uuid.uuid4())[:8]
        start_time = datetime.utcnow()

        # Log the request
        self._log_request(request_id, question, code, conversation_history)

        try:
            # Build and send request (placeholder)
            # messages = self._build_messages(question, code, conversation_history)
            # response = self.client.messages.create(...)

            latency_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
            cost = self._calculate_cost(1000, 200)  # Placeholder tokens

            # Log the response
            self._log_response(
                request_id,
                "response content here",
                1000,  # input_tokens
                200,   # output_tokens
                latency_ms,
                cost
            )

            return {
                "content": "response content",
                "request_id": request_id,
                "latency_ms": latency_ms,
                "cost": cost
            }

        except Exception as e:
            self._log_error(request_id, type(e).__name__, str(e))
            raise

    def _log_request(self, request_id: str, question: str, code: str,
                     history: list):
        """Log request with full context for reproducibility."""
        self.logger.info(json.dumps({
            "event": "request",
            "request_id": request_id,
            "timestamp": datetime.utcnow().isoformat(),
            "prompt_version": self.PROMPT_VERSION,
            "question_preview": question[:100],
            "code_tokens": len(code) // 4 if code else 0,
            "history_length": len(history) if history else 0,
        }))

    def _log_response(self, request_id: str, output: str, in_tokens: int,
                      out_tokens: int, latency_ms: float, cost: float):
        """Log response with metrics."""
        self.logger.info(json.dumps({
            "event": "response",
            "request_id": request_id,
            "timestamp": datetime.utcnow().isoformat(),
            "output_preview": output[:100],
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "latency_ms": round(latency_ms, 2),
            "cost_dollars": round(cost, 6),
        }))

    def _log_error(self, request_id: str, error_type: str, message: str):
        """Log errors with full context."""
        self.logger.error(json.dumps({
            "event": "error",
            "request_id": request_id,
            "timestamp": datetime.utcnow().isoformat(),
            "error_type": error_type,
            "message": message,
        }))

    def _calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate request cost based on tokens.

        Placeholder - implement pricing logic for your model/provider.
        """
        input_cost = (input_tokens / 1_000_000) * 0.003
        output_cost = (output_tokens / 1_000_000) * 0.006
        return input_cost + output_cost


# --- Section: Documentation as Debugging Infrastructure ---

class DocumentationTemplate:
    """Template for documenting engineering decisions."""

    @staticmethod
    def prompt_documentation_template() -> str:
        """Template for documenting a prompt version."""
        return """# Prompt: customer_support_v2.3.0

## Purpose
Generate suggested responses for customer support agents handling billing questions.

## Design Decisions
- Uses "suggest" framing, not "respond as" to keep agent in control
- Includes product context in system prompt to reduce hallucinations
- Explicit instruction to cite policy when relevant

## Known Limitations
- Struggles with multi-product billing scenarios
- May miss context from very long conversation histories (>20 turns)
- Doesn't handle refund edge cases well

## Test Results (2026-02-09)
- Overall accuracy: 78%
- Billing accuracy: 82%
- Refund accuracy: 65% (known issue)
- Regression tests: 47/50 passing

## Changes from v2.2.0
- Added explicit instruction to cite policy documents
- Removed "be concise" instruction (was cutting off important details)
- Increased context window for product info

## Rollback Instructions
If regressions detected, revert to v2.2.0 and investigate before re-deploying.
"""

    @staticmethod
    def system_documentation_items() -> List[str]:
        """Documentation items for the overall system."""
        return [
            "Architecture decisions and alternatives considered",
            "How the system fails and warning signs",
            "Step-by-step debugging guide for common issues",
            "Metric definitions and calculation methods",
            "Known limitations and work-arounds"
        ]


# --- Section: Common Anti-Patterns ---

class AntiPatterns:
    """Common mistakes in engineering AI systems."""

    @staticmethod
    def it_works_on_my_machine() -> Dict[str, str]:
        """Anti-pattern: Demo works, production fails."""
        return {
            "problem": "Demo environment ≠ production environment",
            "fix": "Test with real production data (anonymized)",
            "practice": "Monitor production metrics separately from test metrics"
        }

    @staticmethod
    def prompt_hoarding() -> Dict[str, str]:
        """Anti-pattern: Prompts in notebooks, not version control."""
        return {
            "problem": "No one knows what version is deployed",
            "fix": "Centralized prompt storage with version control",
            "practice": "Single source of truth, deployment from repo only"
        }

    @staticmethod
    def metrics_theater() -> Dict[str, str]:
        """Anti-pattern: Metrics that don't reflect real quality."""
        return {
            "problem": "High scores on benchmarks, low satisfaction in production",
            "fix": "Start with metrics that matter to users",
            "practice": "Can users complete tasks? Are they satisfied?"
        }

    @staticmethod
    def debugging_by_hope() -> Dict[str, str]:
        """Anti-pattern: Changing things randomly."""
        return {
            "problem": "Not measuring before/after, no understanding of improvements",
            "fix": "Every change measured, success criteria defined first",
            "practice": "If you can't measure it, you can't improve it"
        }

    @staticmethod
    def overtesting() -> Dict[str, str]:
        """Anti-pattern: Testing so thoroughly iteration stalls."""
        return {
            "problem": "More time testing than improving",
            "fix": "Tiered testing strategy",
            "practice": "Fast checks every change, deeper evaluation less frequently"
        }


if __name__ == "__main__":
    print("=" * 70)
    print("Chapter 3: The Engineering Mindset")
    print("=" * 70)

    # --- Debugging Process ---
    print("\n1. Systematic Debugging Process:")
    print("-" * 70)
    steps = [
        "1. Observe - What exactly went wrong?",
        "2. Quantify - How often? How bad?",
        "3. Isolate - Which inputs trigger it?",
        "4. Hypothesize - What's causing this?",
        "5. Test - Design an experiment",
        "6. Fix - Make minimal targeted change",
        "7. Verify - Confirm without breaking other things"
    ]
    for step in steps:
        print(f"   {step}")

    # --- Change One Thing Rule ---
    print("\n2. Most Important Rule: Change One Thing at a Time")
    print("-" * 70)
    print("   When you change multiple variables simultaneously:")
    print("   - You can't know what helped")
    print("   - You can't know what hurt")
    print("   - Hidden problems get masked")
    print("   Solution: Change one variable, measure, repeat")

    # --- Debugging Diary ---
    print("\n3. Debugging Diary Example: Refund Policy Bot")
    print("-" * 70)
    print("   Day 1: Observe logs → found 145K token conversation")
    print("   Day 2: Quantify → long conversations 6x higher error rate")
    print("   Day 3: Hypothesize → context rot diluting system prompt")
    print("   Day 4: Fix → repeat policy near user question")
    print("   Day 5: Verify → error rate down from 23% to 4.2%")

    # --- Testing ---
    print("\n4. Testing AI Systems:")
    print("-" * 70)
    print("   Traditional testing: Does it work? (pass/fail)")
    print("   AI testing: How well, on what percentage of inputs?")
    print("   Key: Build regression suite from real failures")

    # --- Anti-patterns ---
    print("\n5. Common Anti-Patterns to Avoid:")
    print("-" * 70)
    print("   • It Works on My Machine (test with real production data)")
    print("   • Prompt Hoarding (use version control)")
    print("   • Metrics Theater (measure what users care about)")
    print("   • Debugging by Hope (measure everything)")
    print("   • Overtesting (tier your testing strategy)")

    # --- CodebaseAI Evolution ---
    print("\n6. CodebaseAI Evolution:")
    print("-" * 70)
    print("   v0.1: Paste code, ask question (Chapter 1)")
    print("   v0.2: Add context awareness (Chapter 2)")
    print("   v0.3: Add engineering infrastructure")
    print("        - Structured logging")
    print("        - Prompt version tracking")
    print("        - Error logging with context")
    print("        - Cost calculation")
    print("        - Latency measurement")

    print("\n" + "=" * 70)
    print("Key Insight: Engineering is slow for the first fix,")
    print("fast for every fix after. Choose the approach that compounds.")
    print("=" * 70)
