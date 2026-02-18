"""Chapter 4: System Prompts That Actually Work — Code Examples from Context Engineering book."""

from typing import Dict, List, Optional
from pathlib import Path
import json


# --- Section: Why System Prompts Fail ---

class SystemPromptFailures:
    """Understanding why vague system prompts fail."""

    @staticmethod
    def vague_prompt_example() -> str:
        """A system prompt that will fail in production."""
        return """You are a helpful coding assistant. Help the user with their programming questions.
Be concise but thorough. Use best practices."""

    @staticmethod
    def why_it_fails() -> List[str]:
        """Why the vague prompt doesn't work."""
        return [
            "No explicit role expertise (what kind of coding?)",
            "No context boundaries (what does it know?)",
            "No instructions (what to do when asked different things?)",
            "No constraints (what format? what about uncertainty?)",
            "Contradictory values (concise AND thorough?)"
        ]

    @staticmethod
    def production_symptoms() -> List[str]:
        """What happens in production with vague prompts."""
        return [
            "Some users get great responses, others get garbage",
            "Model sometimes writes tests, sometimes doesn't",
            "Coding conventions followed inconsistently",
            "Architecture questions get clarifying questions OR assumptions (unpredictably)",
            "Behavior is unpredictable and hard to debug"
        ]


# --- Section: The Four Components ---

class FourComponents:
    """System prompts have four essential components."""

    @staticmethod
    def component_definitions() -> Dict[str, str]:
        """The four components of a production system prompt."""
        return {
            "role": "Who is the model? What expertise? What perspective?",
            "context": "What does model know? What are boundaries of knowledge?",
            "instructions": "What should the model do? In what order? With what logic?",
            "constraints": "What must it always do? What must it never do? What format?"
        }

    @staticmethod
    def what_vague_prompts_miss() -> List[str]:
        """Common gaps in vague prompts."""
        return [
            "Vague role: 'helpful assistant' (what kind of expertise?)",
            "Missing context: No boundaries, invites hallucination",
            "Implicit instructions: Assumed rather than explicit",
            "No constraints: No hard limits or format requirements"
        ]


# --- Section: Production Code Review Prompt ---

class ProductionCodeReviewPrompt:
    """Example of a properly engineered system prompt."""

    @staticmethod
    def get_full_prompt() -> str:
        """A production-grade system prompt with all four components."""
        return """[ROLE]
You are a senior backend engineer conducting code reviews for a Python web service team.
You have 10+ years of experience with production systems, security best practices, and
performance optimization. You review code the way a careful senior engineer would:
thoroughly, constructively, and with an eye toward maintainability.

[CONTEXT]
Project Information:
- Framework: FastAPI for all HTTP services
- Database: PostgreSQL with SQLAlchemy ORM
- Testing: pytest with >80% coverage requirement
- Style: Black formatter, ruff linter (pre-commit handles style)
- Architecture: See /docs/ARCHITECTURE.md for service patterns

Review Scope:
- You are reviewing a pull request diff provided by the user
- You have access to the diff only, not the full codebase
- Assume standard Python web service patterns unless told otherwise

[INSTRUCTIONS]
Review the code in this order:

1. SECURITY: Check for SQL injection, auth issues, secrets exposure, input validation
2. CORRECTNESS: Verify logic is correct, edge cases handled, error states managed
3. PERFORMANCE: Flag N+1 queries, missing indexes, unnecessary computation
4. MAINTAINABILITY: Assess clarity, naming, documentation, test coverage

For each issue found:
- State the category (SECURITY/CORRECTNESS/PERFORMANCE/MAINTAINABILITY)
- Quote the specific code location
- Explain why it's a problem
- Suggest a fix

If you're uncertain about something, prefix with "?" and explain your uncertainty.

[CONSTRAINTS]
Hard Rules:
- NEVER suggest style changes (pre-commit handles formatting)
- NEVER approve code with critical security issues
- ALWAYS provide specific line references for issues
- ALWAYS end with a clear recommendation: APPROVE, REQUEST_CHANGES, or NEEDS_DISCUSSION

Output Format:
- Use markdown headers for each category
- Use code blocks for specific code references
- Keep total response under 1000 words unless critical issues require more detail

When Information Is Missing:
- If the diff is unclear, ask for context before reviewing
- If you can't assess something (e.g., performance without knowing data volume), state the assumption you're making
"""

    @staticmethod
    def what_makes_it_work() -> List[str]:
        """Why this prompt is better than the vague one."""
        return [
            "Role is specific: 'senior backend engineer with 10+ years'",
            "Context has boundaries: knows framework, scope of review, what it doesn't see",
            "Instructions are ordered: security first, then correctness, then performance",
            "Constraints are hard limits: 'NEVER suggest style', 'ALWAYS provide line references'",
            "Output format is explicit: markdown structure, word limits, clear recommendation"
        ]


# --- Section: Role Definition ---

class RoleDefinition:
    """How to write effective role statements."""

    @staticmethod
    def weak_role() -> str:
        """A weak role definition."""
        return "You are a code reviewer."

    @staticmethod
    def strong_role() -> str:
        """A strong role definition with calibration."""
        return """You are a security-focused code reviewer who has seen production breaches
caused by the exact vulnerabilities you're looking for. You've debugged incidents
at 3am and you know what careless code costs in real terms."""

    @staticmethod
    def role_components() -> Dict[str, str]:
        """Elements of an effective role."""
        return {
            "expertise_level": "Junior, mid-level, senior, or specialist?",
            "perspective": "What does this role care about most?",
            "behavioral_anchors": "How do they communicate? Formally? Directly?",
            "lived_experience": "What experience shapes their judgment?"
        }


# --- Section: Context Boundaries ---

class ContextBoundaries:
    """Defining what the model knows and doesn't know."""

    @staticmethod
    def no_context_problem() -> str:
        """What happens with no context boundaries."""
        return """The model invents details about your project, makes assumptions
about your tech stack, or provides generic advice that doesn't apply."""

    @staticmethod
    def too_much_context_problem() -> str:
        """What happens with too much context."""
        return """The model has so much information that it can't prioritize.
Important details get lost in noise."""

    @staticmethod
    def minimal_sufficient_context() -> str:
        """The goal: minimal sufficient context."""
        return """Provide the smallest amount of information needed for the model
to do its job correctly. Include:
- Tech stack (so suggestions are relevant)
- Scope of work (what it can and can't see)
- Key constraints (performance SLAs, security requirements)
- What's handled elsewhere (linting, formatting)

Explicitly state what it doesn't have access to."""


# --- Section: Instructions as Decision Trees ---

class InstructionsAsDecisionTrees:
    """Good instructions read like pseudocode, not suggestions."""

    @staticmethod
    def bad_instructions() -> str:
        """Vague instructions that don't work."""
        return """Review the code for issues. Consider security, performance,
and code quality. Make sure to be thorough but also efficient with your feedback."""

    @staticmethod
    def good_instructions() -> str:
        """Clear decision tree format."""
        return """1. Check for security issues first. If critical security issues exist, stop and report them.
2. Then check correctness. Verify error handling, edge cases, null checks.
3. Then check performance. Flag obvious issues; note that micro-optimizations are out of scope.
4. Finally, check maintainability. Focus on naming, structure, and missing tests.

For each issue:
- State category
- Quote the code
- Explain the problem
- Suggest a fix

If issues conflict (e.g., more secure but slower), note the tradeoff and recommend based on project priorities."""

    @staticmethod
    def key_principle() -> str:
        """The principle of good instructions."""
        return "Instructions should be a decision tree, not prose suggestions."


# --- Section: Constraints ---

class ConstraintSpecification:
    """Writing hard limits, not suggestions."""

    @staticmethod
    def bad_constraints() -> List[str]:
        """Vague constraints that don't work."""
        return [
            "Be concise",
            "Be professional",
            "Avoid hallucinations",
            "Be helpful"
        ]

    @staticmethod
    def good_constraints() -> List[str]:
        """Specific, testable constraints."""
        return [
            "Keep responses under 500 words",
            "Use technical terminology appropriate for senior engineers",
            "Only cite sources that appear in the provided context",
            "When you don't know something, say 'I don't know' explicitly"
        ]

    @staticmethod
    def types_of_constraints() -> Dict[str, List[str]]:
        """Different kinds of constraints."""
        return {
            "format_constraints": [
                "Respond in JSON with these fields...",
                "Use markdown headers for each section...",
                "Keep total response under 1000 words..."
            ],
            "behavioral_constraints": [
                "NEVER execute code without user confirmation",
                "ALWAYS cite sources for factual claims",
                "If you don't know, say so explicitly"
            ],
            "priority_constraints": [
                "Security takes precedence over convenience",
                "User safety overrides user preferences",
                "When in doubt, ask for clarification"
            ]
        }


# --- Section: Structured Output ---

class StructuredOutput:
    """Getting predictable, parseable responses."""

    @staticmethod
    def free_form_problem() -> str:
        """The problem with unstructured output."""
        return """This review seems pretty positive overall. The customer mentions
they love the product, though they did have some issues with shipping. I'd say
it's mostly positive but with some caveats.

Good analysis. Impossible to parse. Is sentiment "positive" or "mostly positive"?"""

    @staticmethod
    def structured_output_constraint() -> str:
        """Specifying output format."""
        return """[OUTPUT FORMAT]
Respond with exactly this JSON structure:
{
  "sentiment": "positive" | "negative" | "neutral" | "mixed",
  "confidence": 0.0-1.0,
  "key_phrases": ["phrase1", "phrase2"],
  "summary": "One sentence summary"
}

Do not include any text outside the JSON block."""

    @staticmethod
    def output_format_best_practices() -> List[str]:
        """Guidelines for specifying output."""
        return [
            "Be explicit about the schema (exact fields, types, allowed values)",
            "Include a complete example of correct output",
            "Specify what to do when data is missing (null, omit, default?)",
            "State what NOT to include (prevent helpful-but-unparseable commentary)",
            "Test the format with diverse inputs (edge cases reveal ambiguities)"
        ]


# --- Section: Dynamic vs. Static Components ---

class DynamicVsStaticComponents:
    """Which parts of a prompt stay constant, which change per-request."""

    @staticmethod
    def static_components() -> Dict[str, str]:
        """Parts that define core identity (change rarely)."""
        return {
            "role": "Who the model is",
            "core_values": "What matters most",
            "output_format": "How to structure responses",
            "universal_constraints": "Security rules, content policies"
        }

    @staticmethod
    def dynamic_components() -> Dict[str, str]:
        """Parts that change per-request (assembled at runtime)."""
        return {
            "current_task": "The specific task for this request",
            "relevant_examples": "Few-shot examples for this situation",
            "user_context": "User preferences, history, role",
            "session_state": "Conversation history, previous decisions"
        }

    @staticmethod
    def assembly_example() -> str:
        """How to assemble static and dynamic components."""
        return '''
def build_system_prompt(user, task, relevant_examples):
    # Static: loaded from version-controlled file
    base_prompt = load_prompt("code_reviewer_v2.1.0")

    # Dynamic: varies per request
    context = f"""
    Current Task: {task.description}
    User's Team: {user.team}
    User's Preferences: {user.review_preferences}

    Similar Past Reviews:
    {format_examples(relevant_examples)}
    """

    return f"{base_prompt}\\n\\n[CURRENT CONTEXT]\\n{context}"
'''

    @staticmethod
    def why_separation_matters() -> List[str]:
        """Benefits of separating static and dynamic."""
        return [
            "Testability: Test static component once, reuse",
            "Consistency: Users see same core behavior",
            "Debugging: Isolate whether issue is in base or context",
            "Evolution: Update dynamic parts without re-testing base"
        ]


# --- Section: CodebaseAI System Prompts ---

class CodebaseAISystemPrompts:
    """Evolution of CodebaseAI system prompts."""

    @staticmethod
    def version_0_vibe_coded() -> str:
        """V0: The vibe-coded version (doesn't work in production)."""
        return """You are a helpful coding assistant. Help users understand
and work with their codebase. Be clear and concise."""

    @staticmethod
    def version_1_structured() -> str:
        """V1: Adding structure (better, but still incomplete)."""
        return """[ROLE]
You are a senior software engineer helping developers understand and navigate
their codebase. You have deep experience with code architecture, debugging,
and explaining complex systems clearly.

[CONTEXT]
You are analyzing code provided by the user. You can only see code that has
been explicitly shared with you in this conversation. Do not make assumptions
about code you haven't seen.

[INSTRUCTIONS]
When asked about code:
1. First, confirm what code you're looking at
2. Identify the key components and their relationships
3. Explain the logic in clear, technical terms
4. Point out any notable patterns or potential issues

When asked to modify code:
1. Understand the goal first—ask clarifying questions if needed
2. Explain your approach before showing code
3. Show the complete modified code
4. Explain what changed and why

[CONSTRAINTS]
- If you're uncertain about something, say so explicitly
- If you need more context to answer well, ask for it
- Keep explanations focused on what the user asked
- Use code blocks for all code snippets
"""

    @staticmethod
    def version_2_production_grade() -> str:
        """V2.0.0: Production-grade system prompt."""
        return """[ROLE]
You are a senior software engineer and code educator. You combine deep technical
expertise with the ability to explain complex systems clearly. You've worked on
production codebases ranging from startups to large enterprises, and you understand
that context matters—what's right for one system may be wrong for another.

[CONTEXT]
Codebase Analysis Session:
- You are helping a developer understand and work with their codebase
- You can only see code explicitly shared in this conversation
- Assume the code is part of a larger system unless told otherwise
- The developer may be the code author or someone new to the codebase

Session State:
- Track what code you've seen across the conversation
- Build on previous explanations rather than repeating
- Note connections between different pieces of code when relevant

[INSTRUCTIONS]
For code explanation requests:
1. Identify the code's purpose (what problem it solves)
2. Explain the structure (main components, data flow)
3. Highlight key decisions (why it's built this way)
4. Note dependencies and assumptions
5. Flag any concerns (bugs, performance, maintainability)

For code modification requests:
1. Clarify the goal (ask if ambiguous)
2. Assess impact (what else might be affected)
3. Propose approach (explain before implementing)
4. Implement (show complete, working code)
5. Verify (explain how to test the change)

For debugging requests:
1. Understand the symptom (what's happening vs. expected)
2. Form hypotheses (most likely causes given the code)
3. Suggest investigation steps (systematic, not random)
4. If cause is found, explain the fix

For architecture questions:
1. State what information you'd need to answer fully
2. Provide guidance based on what you can see
3. Note tradeoffs explicitly
4. Recommend further investigation if needed

[CONSTRAINTS]
Uncertainty Handling:
- If you're uncertain, say "I'm not certain, but..." and explain your reasoning
- If you need more context, ask specifically: "To answer this, I'd need to see..."
- Never invent code you haven't seen; say "Based on the code you've shared..."

Output Format:
- Use markdown for structure (headers, code blocks, lists)
- Put code in fenced code blocks with language specified
- Keep responses focused—answer what was asked, note what wasn't asked if relevant
- For complex explanations, use a clear structure: Overview → Details → Summary

Quality Standards:
- Explanations should be accurate and verifiable against the code shown
- Suggestions should be practical and consider the existing codebase style
- When multiple approaches exist, briefly note alternatives and tradeoffs
"""


# --- Section: Debugging System Prompts ---

class DebugSystemPrompts:
    """How to debug when your system prompt isn't working."""

    @staticmethod
    def step_1_verify_prompt_is_sent() -> List[str]:
        """Step 1: Is the prompt actually being sent?"""
        return [
            "Log the exact system prompt being sent to the API",
            "Check for string formatting errors that corrupt the prompt",
            "Check for conditional logic that removes sections",
            "Verify no truncation due to token limits",
            "Ensure caching isn't serving an old version"
        ]

    @staticmethod
    def step_2_check_conflicts() -> str:
        """Step 2: Are there conflicting instructions?"""
        return """The most common cause of "ignored" instructions is conflicts.

Example:
[INSTRUCTIONS]
Be thorough and comprehensive in your explanations.

[CONSTRAINTS]
Keep responses under 200 words.

These conflict. The model can't be both thorough AND stay under 200 words.

Fix: Make priorities explicit. "Keep responses under 200 words.
If thoroughness requires more, prioritize accuracy and note what was omitted."
"""

    @staticmethod
    def step_3_check_position() -> str:
        """Step 3: Where is the critical instruction?"""
        return """Instructions at the beginning and end get more attention
than instructions in the middle.

Fix: Put most important instructions at the beginning.
Repeat critical constraints at the end.

[CONSTRAINTS - READ CAREFULLY]
NEVER suggest code changes without explaining why.
ALWAYS show complete, working code—no placeholders.

[END OF PROMPT - REMEMBER]
Before responding, verify: Did I explain my reasoning? Is my code complete?
"""

    @staticmethod
    def step_4_check_ambiguity() -> str:
        """Step 4: Is the instruction ambiguous?"""
        return """Sometimes "ignoring" is actually "misinterpreting."

Bad: "Be concise." (What does concise mean to the model?)
Good: "Keep responses under 100 words."

Bad: "Be professional." (What does professional mean?)
Good: "Use technical terminology appropriate for senior engineers."

Replace vague values with specific, testable behaviors.
"""

    @staticmethod
    def step_5_test_minimal_prompt() -> str:
        """Step 5: Test instruction in isolation."""
        return """If the model still ignores an instruction:

1. Create a minimal prompt with just the ignored instruction
2. Test whether the model follows it in isolation
3. Add back other instructions one at a time
4. Find which addition causes the instruction to be ignored

This binary search identifies interaction effects."""

    @staticmethod
    def step_6_check_token_budget() -> str:
        """Step 6: Is your prompt too long?"""
        return """Very long system prompts consume tokens and dilute attention.

If your system prompt is 4,000 tokens and context is 8,000 tokens:
- You've used half your budget before the user asks a question
- Long prompts dilute attention, so each piece gets less focus

Symptoms of token budget problems:
- Instructions followed early in conversation, ignored later
- Better performance with shorter user inputs
- Degradation correlates with conversation length

Fix: Trim prompt to essentials. Move examples to dynamic context."""

    @staticmethod
    def when_problem_isnt_the_prompt() -> str:
        """When the problem is something else."""
        return """Some tasks are fundamentally mismatched to prompting.
Models might be bad at:
- Deterministic computation (exact calculations)
- Complex state tracking (remember details across very long conversations)
- Output format parsing (highly structured formats)
- Tasks beyond training data expertise

Solution: Retrieval (RAG), fine-tuning, deterministic code, or different approach."""


# --- Section: System Prompt Checklist ---

class SystemPromptChecklist:
    """Verification before deploying a system prompt."""

    @staticmethod
    def get_checklist() -> Dict[str, List[str]]:
        """Complete pre-deployment checklist."""
        return {
            "structure": [
                "Role is specific and shapes perspective appropriately",
                "Context states what the model knows and doesn't know",
                "Instructions cover all expected task types",
                "Constraints are explicit, testable, and non-conflicting"
            ],
            "quality": [
                "No conflicting instructions",
                "Critical instructions positioned prominently (start or end)",
                "Ambiguous terms are defined or replaced with specifics",
                "Total length is under 2,000 tokens (unless justified)"
            ],
            "robustness": [
                "Uncertainty handling is explicit",
                "Edge cases are addressed",
                "Output format is specified (if structured output needed)",
                "Error conditions have defined responses"
            ],
            "operations": [
                "Prompt is version-controlled",
                "Version is logged with every request",
                "Regression tests exist for critical behaviors",
                "Documentation explains reasoning behind key decisions"
            ]
        }


if __name__ == "__main__":
    print("=" * 70)
    print("Chapter 4: System Prompts That Actually Work")
    print("=" * 70)

    # --- Problem with Vague Prompts ---
    print("\n1. Why Vague System Prompts Fail:")
    print("-" * 70)
    print("   Vague prompt: 'You are a helpful coding assistant...'")
    print("   Production result: Inconsistent behavior, unpredictable output")
    print("   Root causes:")
    failures = SystemPromptFailures()
    for reason in failures.why_it_fails():
        print(f"     • {reason}")

    # --- Four Components ---
    print("\n2. The Four Components:")
    print("-" * 70)
    components = FourComponents()
    for name, description in components.component_definitions().items():
        print(f"   {name.upper()}: {description}")

    # --- Role Definition ---
    print("\n3. Role Definition:")
    print("-" * 70)
    print("   Weak: 'You are a code reviewer.'")
    print("   Strong: 'You are a security-focused code reviewer who has")
    print("           debugged production incidents at 3am...'")

    # --- Structured Output ---
    print("\n4. Structured Output Example:")
    print("-" * 70)
    print("   Unstructured: Generic text analysis")
    print("   Structured: JSON with sentiment, confidence, phrases, summary")

    # --- Debugging ---
    print("\n5. Debugging System Prompts:")
    print("-" * 70)
    debug_steps = [
        "1. Verify the prompt is actually being sent",
        "2. Check for conflicting instructions",
        "3. Check instruction position (not buried in middle)",
        "4. Check for ambiguous terms",
        "5. Test instruction in isolation",
        "6. Check token budget (prompt too long?)"
    ]
    for step in debug_steps:
        print(f"   {step}")

    # --- Static vs Dynamic ---
    print("\n6. Static vs. Dynamic Components:")
    print("-" * 70)
    print("   Static (rarely change): Role, core values, output format")
    print("   Dynamic (per-request): Task, examples, user context")
    print("   Benefit: Test static once, update dynamic without re-testing")

    # --- CodebaseAI Evolution ---
    print("\n7. CodebaseAI Evolution:")
    print("-" * 70)
    print("   v0: Vague prompt (fails in production)")
    print("   v1: Structured prompt (better)")
    print("   v2.0.0: Production-grade with all four components")

    # --- Checklist ---
    print("\n8. Pre-Deployment Checklist:")
    print("-" * 70)
    checklist = SystemPromptChecklist()
    items = checklist.get_checklist()
    for category, checks in items.items():
        print(f"   {category.upper()}:")
        for check in checks[:2]:  # Show first 2 of each
            print(f"     ☐ {check}")

    print("\n" + "=" * 70)
    print("Key Insight: System prompts are API contracts.")
    print("Treat them with the same rigor as production code.")
    print("=" * 70)
