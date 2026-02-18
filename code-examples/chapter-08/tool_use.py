"""
Chapter 8: Tool Use and Function Calling
Code Examples

Complete, runnable implementations from Chapter 8.
"""

from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Optional
from collections import defaultdict
import subprocess
import json
import time
import random


# -----------------------------------------------------------------------------
# Tool Result Structure
# -----------------------------------------------------------------------------

@dataclass
class ToolResult:
    """Standardized tool result."""
    success: bool
    data: str | dict | None = None
    error: str | None = None
    error_type: str | None = None


# -----------------------------------------------------------------------------
# CodebaseTools - Full Implementation
# -----------------------------------------------------------------------------

class CodebaseTools:
    """
    Tools for CodebaseAI v0.7.0.

    Provides three capabilities:
    - read_file: Read source files with security boundaries
    - search_codebase: Search indexed code using RAG
    - run_tests: Execute tests with sandboxing

    Example:
        >>> tools = CodebaseTools("./my-project", rag_system)
        >>> result = tools.execute("read_file", {"path": "src/main.py"})
        >>> print(result.data if result.success else result.error)
    """

    VERSION = "0.7.0"

    def __init__(
        self,
        project_root: str,
        rag_system,
        allowed_extensions: list[str] = None,
        confirm_destructive: Callable[[str], bool] = None
    ):
        self.project_root = Path(project_root).resolve()
        self.rag = rag_system
        self.allowed_extensions = allowed_extensions or [
            ".py", ".js", ".ts", ".md", ".txt", ".json", ".yaml", ".yml"
        ]
        self.confirm = confirm_destructive or (lambda x: True)

        self.tool_definitions = [
            self._read_file_definition(),
            self._search_codebase_definition(),
            self._run_tests_definition(),
        ]

    def _read_file_definition(self) -> dict:
        return {
            "name": "read_file",
            "description": """Read file contents. Use when you need to see implementation details or verify file contents. Only reads files within project; large files truncated.
Examples: read_file(path="src/auth.py"), read_file(path="config/settings.json")""",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to project root"}
                },
                "required": ["path"]
            }
        }

    def _search_codebase_definition(self) -> dict:
        return {
            "name": "search_codebase",
            "description": """Search for code using semantic search. Use to find implementations, locate usages, or discover related code.
Examples: search_codebase(query="authentication"), search_codebase(query="class User", max_results=5)""",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Function name, class name, or concept"},
                    "max_results": {"type": "integer", "description": "Max results (1-20)", "default": 5}
                },
                "required": ["query"]
            }
        }

    def _run_tests_definition(self) -> dict:
        return {
            "name": "run_tests",
            "description": """Run pytest tests. Use to verify code changes or check test status. Times out after 60s.
Examples: run_tests(), run_tests(test_path="tests/test_auth.py")""",
            "parameters": {
                "type": "object",
                "properties": {
                    "test_path": {"type": "string", "description": "Test file or directory", "default": "tests/"},
                    "verbose": {"type": "boolean", "description": "Verbose output", "default": False}
                },
                "required": []
            }
        }

    def execute(self, tool_name: str, parameters: dict) -> ToolResult:
        """Execute a tool by name with given parameters."""
        tools = {
            "read_file": self._read_file,
            "search_codebase": self._search_codebase,
            "run_tests": self._run_tests,
        }

        if tool_name not in tools:
            return ToolResult(success=False, error=f"Unknown tool: {tool_name}", error_type="unknown_tool")

        try:
            return tools[tool_name](**parameters)
        except TypeError as e:
            return ToolResult(success=False, error=f"Invalid parameters: {e}", error_type="validation")
        except Exception as e:
            return ToolResult(success=False, error=f"Execution failed: {e}", error_type="execution")

    def _read_file(self, path: str) -> ToolResult:
        """Read a file with security checks."""
        if not path:
            return ToolResult(success=False, error="Path is required", error_type="validation")

        try:
            target = (self.project_root / path).resolve()
            target.relative_to(self.project_root)
        except (Exception, ValueError):
            return ToolResult(success=False, error="Invalid or disallowed path", error_type="security")

        if target.suffix not in self.allowed_extensions:
            return ToolResult(success=False, error=f"File type {target.suffix} not allowed", error_type="security")

        if not target.exists() or not target.is_file():
            return ToolResult(success=False, error=f"File not found: {path}", error_type="not_found")

        try:
            content = target.read_text()
            if len(content) > 50000:
                content = content[:50000] + f"\n\n[Truncated - {len(content)} chars total]"
            return ToolResult(success=True, data=f"=== {path} ===\n{content}\n=== End of {path} ===")
        except UnicodeDecodeError:
            return ToolResult(success=False, error="Cannot read binary file", error_type="validation")

    def _search_codebase(self, query: str, max_results: int = 5) -> ToolResult:
        """Search codebase using RAG system."""
        if not query:
            return ToolResult(success=False, error="Query is required", error_type="validation")

        try:
            results, _ = self.rag.retrieve(query, top_k=min(20, max(1, max_results)))
            if not results:
                return ToolResult(success=True, data="No results found.")

            formatted = [f"=== Search Results for '{query}' ===\n"]
            for i, r in enumerate(results, 1):
                formatted.append(f"[{i}] {r['source']} ({r['type']}: {r['name']})")
                formatted.append(f"    Preview: {r['content'][:150]}...\n")
            formatted.append("=== End Results ===")
            return ToolResult(success=True, data='\n'.join(formatted))
        except Exception as e:
            return ToolResult(success=False, error=f"Search failed: {e}", error_type="execution")

    def _run_tests(self, test_path: str = "tests/", verbose: bool = False) -> ToolResult:
        """Run tests with sandboxing."""
        full_path = self.project_root / test_path
        try:
            full_path.relative_to(self.project_root)
        except ValueError:
            return ToolResult(success=False, error="Test path must be within project", error_type="security")

        if not full_path.exists():
            return ToolResult(success=False, error=f"Test path not found: {test_path}", error_type="not_found")

        cmd = ["pytest", str(full_path)] + (["-v"] if verbose else [])
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=self.project_root)
            output = f"=== Test Results ===\nExit Code: {result.returncode}\n"
            output += result.stdout[-5000:] if result.stdout else ""
            output += f"\n{result.stderr[-1000:]}" if result.stderr else ""
            output += "\n=== End Results ==="
            return ToolResult(success=result.returncode == 0, data=output)
        except subprocess.TimeoutExpired:
            return ToolResult(success=False, error="Tests timed out after 60s", error_type="timeout")
        except FileNotFoundError:
            return ToolResult(success=False, error="pytest not found", error_type="dependency")

    def format_result(self, result: ToolResult) -> str:
        """Format tool result for inclusion in context."""
        if result.success:
            return str(result.data)
        return f"Tool Error: {result.error}\nSuggestion: {self._get_recovery_suggestion(result.error_type)}"

    def _get_recovery_suggestion(self, error_type: str) -> str:
        suggestions = {
            "not_found": "Verify the path exists. Use search_codebase to find files.",
            "validation": "Check parameter format and try again.",
            "security": "This operation is not allowed.",
            "timeout": "Operation took too long. Try smaller scope.",
            "execution": "Unexpected error. Try different approach.",
        }
        return suggestions.get(error_type, "Check error message and try again.")


# -----------------------------------------------------------------------------
# Dynamic Tool Registry
# -----------------------------------------------------------------------------

class DynamicToolRegistry:
    """Register tools based on task context, not all at once.

    Reduces context token consumption by only registering relevant tools.

    Example:
        >>> registry = DynamicToolRegistry()
        >>> registry.register("read_file", read_file_tool)
        >>> tools = registry.get_tools_for_task("run the tests")
    """

    def __init__(self):
        self.all_tools = {}
        self.base_tools = ["read_file", "search_code", "list_files"]
        self.task_signals = {
            "run_tests": ["test", "pytest", "spec", "verify"],
            "run_command": ["deploy", "build", "ci", "install"],
            "write_file": ["write", "create", "modify", "edit", "fix"],
        }

    def register(self, name: str, tool):
        """Register a tool in the registry."""
        self.all_tools[name] = tool

    def get_tools_for_task(self, task_description: str) -> list[dict]:
        """Select relevant tools based on the task."""
        tools = [self.all_tools[name] for name in self.base_tools if name in self.all_tools]

        task_lower = task_description.lower()
        for tool_name, signals in self.task_signals.items():
            if tool_name in self.all_tools and any(s in task_lower for s in signals):
                tools.append(self.all_tools[tool_name])

        return [t.definition for t in tools]


# -----------------------------------------------------------------------------
# Caching Tool Executor
# -----------------------------------------------------------------------------

class CachingToolExecutor:
    """Cache tool results within a session.

    Example:
        >>> executor = CachingToolExecutor(tools, cache_ttl=300)
        >>> result = executor.execute("read_file", {"path": "src/auth.py"})
        >>> result2 = executor.execute("read_file", {"path": "src/auth.py"})  # From cache
        >>> print(executor.stats)  # {'hits': 1, 'misses': 1}
    """

    def __init__(self, tools: CodebaseTools, cache_ttl: int = 300):
        self.tools = tools
        self.cache = {}
        self.cache_ttl = cache_ttl
        self.stats = {"hits": 0, "misses": 0}

    def execute(self, tool_name: str, params: dict) -> ToolResult:
        cache_key = f"{tool_name}:{json.dumps(params, sort_keys=True)}"

        if cache_key in self.cache:
            result, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                self.stats["hits"] += 1
                return result

        self.stats["misses"] += 1
        result = self.tools.execute(tool_name, params)

        if result.success:  # Only cache successful results
            self.cache[cache_key] = (result, time.time())

        return result

    def invalidate(self, path: str = None):
        """Invalidate cache entries, optionally filtered by path."""
        if path is None:
            self.cache.clear()
        else:
            self.cache = {
                k: v for k, v in self.cache.items()
                if path not in k
            }


# -----------------------------------------------------------------------------
# Rate Limiter
# -----------------------------------------------------------------------------

class ToolRateLimiter:
    """Rate limit tool calls per user and globally.

    Example:
        >>> limiter = ToolRateLimiter(per_user_per_minute=60)
        >>> if limiter.check("user123", "session456"):
        ...     result = tools.execute(tool_name, params)
        ... else:
        ...     return ToolResult(success=False, error="Rate limit exceeded")
    """

    def __init__(self, per_user_per_minute: int = 60, per_session_total: int = 200):
        self.per_user_per_minute = per_user_per_minute
        self.per_session_total = per_session_total
        self.user_calls: dict[str, list[float]] = defaultdict(list)
        self.session_counts: dict[str, int] = defaultdict(int)

    def check(self, user_id: str, session_id: str) -> bool:
        """Returns True if call is allowed."""
        now = time.time()

        # Clean old entries
        self.user_calls[user_id] = [
            t for t in self.user_calls[user_id] if now - t < 60
        ]

        if len(self.user_calls[user_id]) >= self.per_user_per_minute:
            return False

        if self.session_counts[session_id] >= self.per_session_total:
            return False

        self.user_calls[user_id].append(now)
        self.session_counts[session_id] += 1
        return True


# -----------------------------------------------------------------------------
# Tiered Tool Executor
# -----------------------------------------------------------------------------

class TieredToolExecutor:
    """Execute tools based on permission tiers.

    Tier 1: Unrestricted (read-only)
    Tier 2: Logged (sensitive reads)
    Tier 3: Confirmed (reversible writes)
    Tier 4: Restricted (irreversible actions)

    Example:
        >>> executor = TieredToolExecutor(tools, confirm_fn, audit_fn)
        >>> result = executor.execute("read_file", {"path": "src/auth.py"})  # Tier 1: runs immediately
        >>> result = executor.execute("delete_file", {"path": "temp.py"})    # Tier 4: requires confirmation
    """

    TOOL_TIERS = {
        "read_file": 1, "search_code": 1, "list_files": 1,
        "query_database": 2, "read_logs": 2,
        "write_file": 3, "update_config": 3,
        "delete_file": 4, "send_email": 4, "run_command": 4,
    }

    def __init__(self, tools, confirm_fn=None, audit_fn=None):
        self.tools = tools
        self.confirm = confirm_fn or (lambda desc: True)
        self.audit = audit_fn or (lambda name, params: None)

    def execute(self, tool_name: str, params: dict) -> ToolResult:
        tier = self.TOOL_TIERS.get(tool_name, 4)

        if tier >= 2:
            self.audit(tool_name, params)

        if tier >= 3:
            description = f"{tool_name}({', '.join(f'{k}={v}' for k, v in params.items())})"
            if not self.confirm(description):
                return ToolResult(success=False, error="Cancelled by user", error_type="cancelled")

        return self.tools.execute(tool_name, params)


# -----------------------------------------------------------------------------
# Controlled Agentic Loop
# -----------------------------------------------------------------------------

class ControlledAgenticLoop:
    """Agentic loop with safety controls.

    Example:
        >>> loop = ControlledAgenticLoop(tools, llm)
        >>> response = loop.run("What does the auth module do?")
    """

    MAX_ITERATIONS = 10
    MAX_TOOL_TOKENS = 50000

    def __init__(self, tools, llm):
        self.tools = tools
        self.llm = llm

    def run(self, task: str) -> str:
        tool_tokens_used = 0
        recent_calls = []

        for iteration in range(self.MAX_ITERATIONS):
            response = self._call_llm(task)

            if response.stop_reason != "tool_use":
                return self._extract_text(response)

            for tool_call in self._extract_tool_calls(response):
                call_sig = (tool_call.name, str(tool_call.input))
                if recent_calls.count(call_sig) >= 2:
                    return self._force_response(
                        "Detected repeated tool calls. Responding with available information."
                    )

                recent_calls.append(call_sig)
                result = self.tools.execute(tool_call.name, tool_call.input)
                tool_tokens_used += self._estimate_tokens(result)

                if tool_tokens_used > self.MAX_TOOL_TOKENS:
                    return self._force_response(
                        "Context budget limit reached. Responding with gathered information."
                    )

        return self._force_response(
            f"Reached {self.MAX_ITERATIONS} iterations. Responding with available information."
        )

    def _call_llm(self, task):
        raise NotImplementedError("Override with your LLM client")

    def _extract_text(self, response) -> str:
        return next(
            (b.text for b in response.content if hasattr(b, "text")),
            "Unable to generate response."
        )

    def _extract_tool_calls(self, response):
        return [b for b in response.content if b.type == "tool_use"]

    def _estimate_tokens(self, result: ToolResult) -> int:
        return len(str(result.data or result.error or "")) // 3

    def _force_response(self, message: str) -> str:
        return message


# -----------------------------------------------------------------------------
# Tool Trace for Debugging
# -----------------------------------------------------------------------------

@dataclass
class ToolTrace:
    """Record of a single tool invocation."""
    iteration: int
    tool_name: str
    parameters: dict
    result: ToolResult
    duration_ms: float
    tokens_consumed: int

    def __str__(self):
        status = "OK" if self.result.success else f"FAIL ({self.result.error_type})"
        return f"[{self.iteration}] {self.tool_name}({self.parameters}) → {status} ({self.duration_ms:.0f}ms)"


class TracedToolExecutor:
    """Execute tools while recording traces for debugging.

    Example:
        >>> executor = TracedToolExecutor(tools)
        >>> result = executor.execute("read_file", {"path": "src/auth.py"}, iteration=1)
        >>> print(executor.get_summary())
    """

    def __init__(self, tools):
        self.tools = tools
        self.traces: list[ToolTrace] = []

    def execute(self, tool_name: str, params: dict, iteration: int = 0) -> ToolResult:
        start = time.time()
        result = self.tools.execute(tool_name, params)
        duration = (time.time() - start) * 1000

        self.traces.append(ToolTrace(
            iteration=iteration,
            tool_name=tool_name,
            parameters=params,
            result=result,
            duration_ms=duration,
            tokens_consumed=len(str(result.data or result.error or "")) // 3,
        ))
        return result

    def get_summary(self) -> str:
        """Summarize the trace for debugging."""
        lines = [f"Tool trace: {len(self.traces)} calls"]
        for trace in self.traces:
            lines.append(f"  {trace}")
        total_tokens = sum(t.tokens_consumed for t in self.traces)
        total_time = sum(t.duration_ms for t in self.traces)
        lines.append(f"Total: {total_tokens} tokens, {total_time:.0f}ms")
        return "\n".join(lines)


# -----------------------------------------------------------------------------
# Agentic Chat Loop
# -----------------------------------------------------------------------------

class AgenticCodebaseAI:
    """
    CodebaseAI v0.7.0 with tool use capabilities.

    Example:
        >>> ai = AgenticCodebaseAI("./my-project", llm_client)
        >>> ai.index()
        >>> response = ai.chat("What does the auth module do?")
    """

    VERSION = "0.7.0"

    SYSTEM_PROMPT = """You are CodebaseAI, an assistant that helps developers understand their codebase.

You have tools: read_file, search_codebase, run_tests.

When answering:
1. Use tools to gather information before responding
2. Cite specific files and line numbers
3. If a tool fails, explain and try alternatives
4. Don't make assumptions—verify with tools"""

    def __init__(self, project_root: str, llm_client):
        # Import here to avoid circular deps
        from advanced_retrieval import CodebaseRAGv2
        self.rag = CodebaseRAGv2(project_root)
        self.tools = CodebaseTools(project_root, self.rag)
        self.llm = llm_client
        self.conversation = []

    def index(self):
        """Index the codebase for search."""
        return self.rag.index()

    def chat(self, user_message: str) -> str:
        """Process a message, potentially using tools."""
        self.conversation.append({"role": "user", "content": user_message})

        response = self.llm.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=4000,
            system=self.SYSTEM_PROMPT,
            tools=self.tools.tool_definitions,
            messages=self.conversation
        )

        # Handle tool use loop
        while response.stop_reason == "tool_use":
            tool_calls = [b for b in response.content if b.type == "tool_use"]

            tool_results = []
            for call in tool_calls:
                result = self.tools.execute(call.name, call.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": self.tools.format_result(result)
                })

            self.conversation.append({"role": "assistant", "content": response.content})
            self.conversation.append({"role": "user", "content": tool_results})

            response = self.llm.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=4000,
                system=self.SYSTEM_PROMPT,
                tools=self.tools.tool_definitions,
                messages=self.conversation
            )

        final_text = next(
            (b.text for b in response.content if hasattr(b, "text")),
            "Unable to generate response."
        )

        self.conversation.append({"role": "assistant", "content": final_text})
        return final_text


if __name__ == "__main__":
    print("Chapter 8: Tool Use and Function Calling")
    print("=" * 50)
    print("\nThis module provides:")
    print("- ToolResult: Standardized result structure")
    print("- CodebaseTools: read_file, search_codebase, run_tests")
    print("- DynamicToolRegistry: Context-aware tool registration")
    print("- CachingToolExecutor: Session-level result caching")
    print("- ToolRateLimiter: Per-user and per-session rate limiting")
    print("- TieredToolExecutor: Permission-based execution tiers")
    print("- ControlledAgenticLoop: Loop with safety controls")
    print("- TracedToolExecutor: Tool execution with debugging traces")
    print("- AgenticCodebaseAI: Full chat loop with tool use")
    print("\nSee docstrings for usage examples.")
