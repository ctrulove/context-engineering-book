"""Chapter 10: Multi-Agent Systems — Code Examples from Context Engineering book."""

import json
import threading
import time
import os
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, List, Any
from datetime import datetime, timedelta


# --- Section: Query Complexity Classification ---

class QueryComplexity(Enum):
    SIMPLE = "simple"    # Single skill needed
    COMPLEX = "complex"  # Multiple skills, coordination required


class ComplexityClassifier:
    """
    Classify query complexity to route appropriately.

    Simple: Single skill, direct answer possible
    Complex: Multiple skills, coordination needed
    """

    PROMPT = """Classify this query as SIMPLE or COMPLEX.

Query: {query}

SIMPLE means:
- Single, direct question
- Needs only ONE skill (search OR test OR explain, not multiple)
- Can be answered in one step

COMPLEX means:
- Requires multiple steps (search THEN test, find THEN explain)
- Needs cross-referencing (find code AND verify behavior)
- Has conditional logic (if X then do Y)

Output only the word SIMPLE or COMPLEX."""

    def __init__(self, llm_client):
        self.llm = llm_client

    def classify(self, query: str) -> QueryComplexity:
        """
        Classify query complexity using keyword heuristics as fallback.

        This heuristic approach works well when no LLM is available:
        - Detects multi-step queries by looking for sequential keywords
        - Detects multi-skill queries by looking for multiple action words

        In production with an LLM available, this would be replaced by:
            response = self.llm.complete(self.PROMPT.format(query=query), ...)
            return QueryComplexity.COMPLEX if "COMPLEX" in response else QueryComplexity.SIMPLE
        """
        query_lower = query.lower()

        # Multi-step indicators: queries that require sequential operations
        # These indicate procedural complexity (do X then do Y)
        multi_step_words = [
            " then ", " after ", " once ", "first ", "next step", "subsequently",
            "run tests", "execute tests", "perform test"
        ]

        # Multi-skill indicators: queries that need multiple specialist types
        # These indicate coordination complexity (need search AND test, etc.)
        multi_skill_patterns = [
            ("run", "test"),         # "run the tests"
            ("find", "test"),        # "find code and test"
            ("search", "test"),      # "search and test"
            ("find", "explain"),     # "find and explain"
            ("search", "explain"),   # "search and explain"
            ("test", "explain"),     # "test and explain"
        ]

        # Check for multi-step keywords
        has_multi_step = any(phrase in f" {query_lower} " for phrase in multi_step_words)

        # Check for multi-skill patterns (use whole word matching)
        has_multi_skill = False
        words_in_query = set(query_lower.split())
        for word1, word2 in multi_skill_patterns:
            if word1 in words_in_query and word2 in words_in_query:
                has_multi_skill = True
                break

        if has_multi_step or has_multi_skill:
            return QueryComplexity.COMPLEX
        return QueryComplexity.SIMPLE


# --- Section: Output Schemas with Validation ---

@dataclass
class SearchResult:
    """Output schema from search agent with validation."""
    files_found: List[str]
    snippets: Dict[str, str]
    search_notes: str

    def __post_init__(self):
        """Validate immediately after construction."""
        if not self.files_found:
            raise ValueError("Search agent returned empty results")
        if len(self.snippets) != len(self.files_found):
            raise ValueError(
                f"Snippet count {len(self.snippets)} != "
                f"file count {len(self.files_found)}"
            )


@dataclass
class TestResult:
    """Output schema from test agent with validation."""
    files_tested: List[str]
    tests_run: int
    passed: int
    failed: int
    failures: Optional[Dict]

    def __post_init__(self):
        """Validate assertions about test results."""
        if self.tests_run != (self.passed + self.failed):
            raise ValueError(
                f"Test count {self.tests_run} != "
                f"passed {self.passed} + failed {self.failed}"
            )
        if self.failed > 0 and not self.failures:
            raise ValueError(
                f"Agent reports {self.failed} failures but provided no details"
            )


@dataclass
class AgentRequest:
    """Agent can request additional context."""
    requested_from: str  # Which agent to ask
    context_needed: str  # Description of what's needed
    reason: str  # Why it's needed


# --- Section: Agent Execution with Validation ---

def execute_agent_with_validation(agent, context, output_schema) -> Any:
    """Execute agent and validate output against schema."""
    try:
        result = agent.execute(context)

        # Validate: attempt to construct the schema
        validated = output_schema(**result)
        return validated

    except ValueError as e:
        # Agent produced invalid output
        return {
            "error": "validation_failed",
            "agent": agent.name,
            "reason": str(e),
            "raw_output": result  # For debugging
        }


# --- Section: Circuit Breaker ---

class CircuitBreaker:
    """
    Fail-fast mechanism: if an agent fails repeatedly,
    don't try it again immediately.
    """

    def __init__(self, failure_threshold: int = 3, timeout_seconds: int = 60):
        self.failure_threshold = failure_threshold
        self.timeout_seconds = timeout_seconds
        self.failures = 0
        self.last_failure_time = None
        self.state = "closed"  # closed, open, half-open

    def call(self, agent_fn, *args, **kwargs):
        """
        Execute agent function with circuit breaker protection.
        """
        if self.state == "open":
            # Circuit is open: check if timeout has passed
            if self.last_failure_time:
                elapsed = (datetime.now() - self.last_failure_time).seconds
                if elapsed < self.timeout_seconds:
                    return {"error": "circuit_open", "agent_unavailable": True}

            # Timeout passed, try again
            self.state = "half-open"
            self.failures = 0

        try:
            result = agent_fn(*args, **kwargs)

            # Success: close the circuit if it was half-open
            if self.state == "half-open":
                self.state = "closed"
                self.failures = 0

            return result

        except Exception as e:
            self.failures += 1
            self.last_failure_time = datetime.now()

            if self.failures >= self.failure_threshold:
                self.state = "open"
                return {"error": "circuit_open", "reason": str(e)}

            return {"error": "agent_failed", "reason": str(e)}


# --- Section: Context Starvation Prevention ---

class Orchestrator:
    """
    Coordinate specialist agents for complex queries.

    Plans subtasks, delegates to specialists, synthesizes results.
    """

    MAX_ITERATIONS = 10

    PLANNING_PROMPT = """Break this query into subtasks for specialist agents.

Query: {query}
User context: {memory}

Available specialists:
- search: Find code, files, patterns in the codebase
- test: Run tests, check results, report failures
- explain: Explain code, concepts, or results to the user

Create a plan. Each subtask should:
- Use exactly one specialist
- Have a clear, specific instruction
- List dependencies (which prior subtasks must complete first)

Output JSON:
{{
  "subtasks": [
    {{"id": "t1", "agent": "search", "task": "specific instruction", "depends_on": []}},
    {{"id": "t2", "agent": "test", "task": "specific instruction", "depends_on": ["t1"]}}
  ],
  "synthesis_instruction": "how to combine results for the user"
}}"""

    def __init__(self, llm_client):
        self.llm = llm_client

    def execute(self, query: str, memory: str, specialists: Dict) -> str:
        """Execute a complex query through coordinated specialists."""

        # Step 1: Create execution plan
        plan = self._create_plan(query, memory)

        # Step 2: Execute subtasks in dependency order
        results = {}
        iteration = 0

        while iteration < self.MAX_ITERATIONS:
            iteration += 1

            for subtask in self._topological_sort(plan["subtasks"]):
                agent = specialists[subtask["agent"]]

                # Build focused context for this agent
                agent_context = {
                    "task": subtask["task"],
                    "prior_results": {
                        dep: results[dep] for dep in subtask["depends_on"]
                    },
                    "memory": memory,
                }

                # Execute with timeout protection
                results[subtask["id"]] = self._execute_with_timeout(
                    agent, agent_context, timeout=30
                )

            # Check for progress
            if self._progress_stalled(results):
                return self._escalate_to_human(query, results)

            break

        # Step 3: Synthesize results
        return self._synthesize(plan.get("synthesis_instruction", ""), results)

    def _create_plan(self, query: str, memory: str) -> dict:
        """
        Generate execution plan by parsing query keywords and creating subtasks.

        This heuristic approach creates a reasonable plan without an LLM:
        - Identifies which specialists to involve based on query keywords
        - Creates dependencies between tasks (search before test, test before explain)
        - Provides clear synthesis instructions

        In production with an LLM:
            response = self.llm.complete(self.PLANNING_PROMPT.format(query=query, memory=memory))
            return json.loads(response)
        """
        query_lower = query.lower()

        # Determine which specialists are needed
        needs_search = any(word in query_lower for word in ["find", "search", "where", "which", "code", "file"])
        needs_test = any(word in query_lower for word in ["test", "run", "check", "verify", "fail", "work"])
        needs_explain = any(word in query_lower for word in ["explain", "why", "how", "what", "understand"])

        # If no specific specialist detected, default to search
        if not (needs_search or needs_test or needs_explain):
            needs_search = True

        subtasks = []
        task_id_counter = 0

        # Create search task if needed
        if needs_search:
            task_id_counter += 1
            subtasks.append({
                "id": f"t{task_id_counter}",
                "agent": "search",
                "task": f"Find code and files related to: {query}",
                "depends_on": []
            })
            search_task_id = f"t{task_id_counter}"

        # Create test task if needed (depends on search)
        if needs_test:
            task_id_counter += 1
            depends_on = [search_task_id] if needs_search else []
            subtasks.append({
                "id": f"t{task_id_counter}",
                "agent": "test",
                "task": f"Run tests for: {query}",
                "depends_on": depends_on
            })
            test_task_id = f"t{task_id_counter}"

        # Create explain task if needed (depends on prior work)
        if needs_explain:
            task_id_counter += 1
            depends_on = []
            if needs_test:
                depends_on = [test_task_id]
            elif needs_search:
                depends_on = [search_task_id]
            subtasks.append({
                "id": f"t{task_id_counter}",
                "agent": "explain",
                "task": f"Explain the following for the user: {query}",
                "depends_on": depends_on
            })

        return {
            "subtasks": subtasks,
            "synthesis_instruction": "Combine search results, test outcomes, and explanations into a comprehensive response"
        }

    def _execute_with_timeout(self, agent, context, timeout=30):
        """Execute agent with timeout protection."""
        try:
            # Placeholder - in production: use timeout mechanism
            return agent.execute(context)
        except TimeoutError:
            return {"error": "timeout", "partial": None}
        except Exception as e:
            return {"error": str(e), "partial": None}

    def _topological_sort(self, subtasks: List[Dict]) -> List[Dict]:
        """
        Sort subtasks using topological sort (Kahn's algorithm).

        Ensures tasks are executed in dependency order:
        - Tasks with no dependencies come first
        - Tasks only run after their dependencies complete

        Returns ordered list suitable for sequential execution.
        """
        # Build task ID to subtask mapping
        task_map = {task["id"]: task for task in subtasks}

        # Build in-degree count (how many dependencies each task has)
        in_degree = {}
        for task in subtasks:
            in_degree[task["id"]] = len(task.get("depends_on", []))

        # Find all tasks with no dependencies (in_degree = 0)
        queue = [task_id for task_id in in_degree if in_degree[task_id] == 0]

        sorted_tasks = []

        while queue:
            # Remove a task with no dependencies
            current_id = queue.pop(0)
            sorted_tasks.append(task_map[current_id])

            # Find tasks that depend on this one
            for task in subtasks:
                if current_id in task.get("depends_on", []):
                    # Reduce in-degree
                    in_degree[task["id"]] -= 1

                    # If now has no dependencies, add to queue
                    if in_degree[task["id"]] == 0:
                        queue.append(task["id"])

        # Check for cycles (shouldn't happen in a valid plan)
        if len(sorted_tasks) != len(subtasks):
            raise ValueError("Circular dependency detected in task plan")

        return sorted_tasks

    def _progress_stalled(self, results: Dict) -> bool:
        """
        Detect if progress has stalled (infinite loop prevention).

        Tracks whether new results have been added since last iteration.
        If no new results appear after multiple iterations, escalate to human.

        In production, this would:
        - Compare result checksums across iterations
        - Track result freshness timestamps
        - Use heuristic metrics (errors increasing, timeouts, empty results)
        """
        # For now, check if we have any successful results
        # A stall is detected when we keep getting empty or error-only results

        if not results:
            return False  # No results yet, not stalled

        # Count error vs successful results
        error_count = 0
        success_count = 0

        for result_id, result in results.items():
            if isinstance(result, dict):
                if result.get("error"):
                    error_count += 1
                elif result.get("files_found") or result.get("passed") or result.get("explanation"):
                    success_count += 1

        # Stalled if all results are errors
        return error_count > 0 and success_count == 0

    def _synthesize(self, instruction: str, results: Dict) -> str:
        """
        Synthesize agent results into a readable response for the user.

        Combines outputs from search, test, and explain agents into coherent format:
        - Search results: list of found files and relevant snippets
        - Test results: pass/fail summary and failure details
        - Explanations: clarifying text from the explain agent

        In production with an LLM, this would use:
            prompt = f"Synthesis instruction: {instruction}\n\nResults:\n{json.dumps(results, indent=2)}"
            response = self.llm.complete(prompt)
            return response
        """
        response_parts = []

        for task_id, result in results.items():
            if isinstance(result, dict):
                if result.get("error"):
                    # Skip errors in synthesis
                    continue

                # Handle search results
                if "files_found" in result and result["files_found"]:
                    response_parts.append(f"\n### Code Found (from {task_id})")
                    response_parts.append(f"Files: {', '.join(result['files_found'])}")
                    if result.get("snippets"):
                        response_parts.append("\nSnippets:")
                        for path, snippet in result["snippets"].items():
                            response_parts.append(f"  {path}:\n    {snippet[:200]}")
                    if result.get("search_notes"):
                        response_parts.append(f"Notes: {result['search_notes']}")

                # Handle test results
                if "tests_run" in result:
                    response_parts.append(f"\n### Test Results (from {task_id})")
                    response_parts.append(
                        f"Tests: {result['passed']}/{result['tests_run']} passed"
                    )
                    if result.get("failed", 0) > 0:
                        response_parts.append(f"Failures: {result['failed']}")
                        if result.get("failures"):
                            response_parts.append("Failed tests:")
                            for test_name, error in result["failures"].items():
                                response_parts.append(f"  - {test_name}: {error[:100]}")

                # Handle explanations
                if "explanation" in result:
                    response_parts.append(f"\n### Explanation (from {task_id})")
                    response_parts.append(result["explanation"])

        if not response_parts:
            return "No results to synthesize."

        return "\n".join(response_parts) or "Synthesis complete but no content to display."

    def _escalate_to_human(self, query: str, state: Dict) -> str:
        """When automation breaks down, escalate gracefully."""
        ticket = {
            "type": "escalation",
            "reason": "multi_agent_loop_detected",
            "user_query": query,
            "last_state": state,
            "timestamp": datetime.now().isoformat()
        }
        return f"Escalated to support: {json.dumps(ticket)}"

    def execute_agent_with_feedback(self, agent, context):
        """
        Execute agent, but allow it to request more context
        if it detects gaps.
        """
        result = agent.execute(context)

        # Check if agent returned a request for more info
        if result.get("needs_more_context"):
            request = result.get("context_request")

            # Fulfill the request from the appropriate source
            additional_context = self._fulfill_context_request(request)

            # Re-execute with augmented context
            context["additional_context"] = additional_context
            return agent.execute(context)

        return result

    def _fulfill_context_request(self, request: AgentRequest) -> Dict:
        """Placeholder - fulfill context request from another agent."""
        return {}


# --- Section: Resource Manager for Deadlock Prevention ---

class ResourceManager:
    """
    Centralized resource management with a defined lock order.

    Prevents deadlocks by always acquiring resources in the same order.
    Uses threading.Lock for actual synchronization.
    """

    # Define a global ordering of resources
    RESOURCE_ORDER = [
        "database_connection",
        "file_lock",
        "cache_lock"
    ]

    def __init__(self):
        """Initialize resource manager with locks for each resource type."""
        # Create a lock for each resource type
        self._locks = {
            resource: threading.Lock()
            for resource in self.RESOURCE_ORDER
        }

    def acquire_resources(self, resource_names: List[str], timeout: int = 30) -> Dict:
        """
        Acquire multiple resources in a defined order.
        Always lock in the same sequence: prevents circular waits.

        Args:
            resource_names: List of resource names to acquire
            timeout: Timeout in seconds for acquiring each lock

        Returns:
            Dictionary of acquired resources with their locks
        """

        # Sort resource names according to RESOURCE_ORDER
        sorted_names = sorted(
            resource_names,
            key=lambda r: self.RESOURCE_ORDER.index(r) if r in self.RESOURCE_ORDER else 999
        )

        acquired = {}
        try:
            for resource_name in sorted_names:
                # Acquire with timeout
                resource = self._acquire_single(resource_name, timeout)
                acquired[resource_name] = resource

            return acquired

        except TimeoutError:
            # Release all acquired resources on failure
            for resource_name in acquired.keys():
                self.release_resource(resource_name)
            raise

    def _acquire_single(self, resource_name: str, timeout: int) -> Any:
        """
        Acquire a single resource using threading.Lock.

        Args:
            resource_name: Name of the resource to acquire
            timeout: Timeout in seconds

        Returns:
            The acquired lock object

        Raises:
            TimeoutError: If lock cannot be acquired within timeout
        """
        if resource_name not in self._locks:
            self._locks[resource_name] = threading.Lock()

        # Attempt to acquire lock with timeout
        lock = self._locks[resource_name]
        acquired = lock.acquire(timeout=timeout)

        if not acquired:
            raise TimeoutError(f"Failed to acquire lock for {resource_name} within {timeout}s")

        return lock

    def release_resource(self, resource_name: str):
        """
        Release a previously acquired resource.

        Args:
            resource_name: Name of the resource to release
        """
        if resource_name in self._locks:
            lock = self._locks[resource_name]
            try:
                lock.release()
            except RuntimeError:
                # Lock was not held (already released or never acquired)
                pass


# --- Section: Timeout with Fallback ---

class OrchestratorWithTimeout:
    """
    Execute agents with timeout and fallback mechanisms.

    Implements timeout using threading + result caching for fallback.
    """

    def __init__(self):
        """Initialize timeout orchestrator with result cache."""
        self._result_cache = {}  # Simple dict-based cache: (agent_name, context_hash) -> result

    def execute_agent_with_timeout(
        self,
        agent,
        context,
        timeout: int = 30
    ) -> dict:
        """
        Execute agent with timeout and fallback.

        If agent exceeds timeout:
        1. Return cached result if available
        2. Otherwise skip agent and continue

        Args:
            agent: Agent to execute
            context: Context dict to pass to agent
            timeout: Timeout in seconds

        Returns:
            Agent result or error dict with fallback indicator
        """

        try:
            # Attempt execution with timeout
            result = self._with_timeout(
                lambda: agent.execute(context),
                timeout_seconds=timeout
            )
            return result

        except TimeoutError:
            # Timeout: fall back to cached result or partial answer
            cached = self._get_cached_result(agent.name, context)
            if cached:
                return {
                    "cached": True,
                    "result": cached,
                    "warning": f"Agent timeout after {timeout}s, using cached result"
                }

            # No cache: return partial result
            return {
                "error": "timeout",
                "agent": agent.name,
                "fallback": "skipping_this_agent"
            }

    def _with_timeout(self, func, timeout_seconds: int) -> Any:
        """
        Execute a function with timeout using threading.

        Runs func in a separate thread and waits for completion.
        If timeout is exceeded, raises TimeoutError.

        Args:
            func: Callable to execute
            timeout_seconds: Timeout in seconds

        Returns:
            Result from func()

        Raises:
            TimeoutError: If func does not complete within timeout
        """
        result_container = []
        exception_container = []

        def target():
            try:
                result = func()
                result_container.append(result)
            except Exception as e:
                exception_container.append(e)

        # Start function in background thread
        thread = threading.Thread(target=target, daemon=True)
        thread.start()

        # Wait for completion with timeout
        thread.join(timeout=timeout_seconds)

        # Check results
        if exception_container:
            raise exception_container[0]

        if result_container:
            return result_container[0]

        # Thread still running after timeout
        raise TimeoutError(f"Function did not complete within {timeout_seconds} seconds")

    def _get_cached_result(self, agent_name: str, context: Dict) -> Optional[Any]:
        """
        Retrieve cached result for agent + context combination.

        Uses simple dict-based cache keyed by (agent_name, context_hash).
        In production, this would use Redis or similar persistent cache.

        Args:
            agent_name: Name of the agent
            context: Context dict

        Returns:
            Cached result if available, None otherwise
        """
        try:
            # Create a cache key from agent name and context
            context_str = json.dumps(context, sort_keys=True, default=str)
            cache_key = f"{agent_name}:{hash(context_str)}"

            return self._result_cache.get(cache_key)
        except Exception:
            # If caching fails, just return None
            return None

    def cache_result(self, agent_name: str, context: Dict, result: Any):
        """
        Cache a result for future use.

        Args:
            agent_name: Name of the agent
            context: Context dict used for execution
            result: Result to cache
        """
        try:
            context_str = json.dumps(context, sort_keys=True, default=str)
            cache_key = f"{agent_name}:{hash(context_str)}"
            self._result_cache[cache_key] = result
        except Exception:
            # If caching fails silently, continue
            pass


# --- Section: Specialist Agents ---

class SearchAgent:
    """
    Specialist: find code in the codebase.

    Returns realistic mock data that represents typical search results.
    In production, this would use an LLM with actual code search tools.
    """

    SYSTEM_PROMPT = """You are a code search specialist.

Your ONLY job: find relevant code in the codebase.
Do NOT explain the code—just find it.
Do NOT run tests—just search.

Tools available:
- search_code(pattern): Find code matching pattern
- read_file(path): Read file contents
- list_files(directory): List directory contents

Output JSON:
{
  "files_found": ["list of relevant file paths"],
  "snippets": {"path": "relevant code snippet"},
  "search_notes": "brief note on what you found"
}"""

    def __init__(self, llm_client, codebase_path):
        self.name = "search"
        self.llm = llm_client
        self.codebase_path = codebase_path
        self.tools = ["search_code", "read_file", "list_files"]

    def execute(self, context: dict) -> dict:
        """
        Find relevant code for the given task.

        Returns realistic mock search results based on task keywords.
        In production with an LLM:
            response = self.llm.complete(
                prompt=f"Search for: {context['task']}",
                tools=self.tools
            )
            return json.loads(response)
        """
        task = context.get("task", "")
        task_lower = task.lower()

        # Generate mock results based on task keywords
        files_found = []
        snippets = {}

        # Simple heuristic: map keywords to mock files
        if any(word in task_lower for word in ["auth", "login", "password"]):
            files_found = ["auth.py", "security.py", "models/user.py"]
            snippets = {
                "auth.py": "def authenticate(username, password):\n    # Verify credentials\n    return user.verify(password)",
                "security.py": "class SecurityManager:\n    def hash_password(self, pwd):\n        return bcrypt.hash(pwd)"
            }
            notes = "Found authentication-related code in 3 files"

        elif any(word in task_lower for word in ["database", "query", "sql"]):
            files_found = ["db.py", "models/schema.py", "migrations/001_init.py"]
            snippets = {
                "db.py": "class Database:\n    def query(self, sql):\n        return self.conn.execute(sql)",
                "models/schema.py": "class User(Base):\n    id = Column(Integer, primary_key=True)\n    email = Column(String)"
            }
            notes = "Found database-related code in 3 files"

        elif any(word in task_lower for word in ["test", "unit", "pytest"]):
            files_found = ["test_main.py", "test_utils.py", "tests/fixtures.py"]
            snippets = {
                "test_main.py": "def test_authenticate():\n    user = authenticate('user', 'pass')\n    assert user is not None",
                "test_utils.py": "def test_hash_password():\n    hashed = hash_password('secret')\n    assert hashed != 'secret'"
            }
            notes = "Found test files with unit tests"

        else:
            # Default: return generic code files
            files_found = ["main.py", "utils.py", "config.py"]
            snippets = {
                "main.py": "def main():\n    print('Application started')",
                "utils.py": "def format_data(data):\n    return json.dumps(data, indent=2)"
            }
            notes = f"Found general code files matching: {task}"

        return self._validate_search_results(
            files_found=files_found,
            snippets=snippets,
            search_notes=notes
        )

    def _validate_search_results(self, files_found, snippets, search_notes):
        """
        Validate that search results are self-consistent.

        Checks that:
        - files_found list is not empty
        - snippets dict has entries for reported files (or close match)
        - search_notes is provided

        This demonstrates the hallucination validation pattern from Chapter 10:
        verifying that agent outputs are internally consistent even when
        we don't have ground truth (like actual file system verification).
        """
        if not files_found:
            return {
                "error": "validation_failed",
                "reason": "Search returned no files",
                "files_found": [],
                "snippets": {},
                "search_notes": ""
            }

        if not snippets:
            return {
                "error": "validation_failed",
                "reason": "Search found files but no code snippets",
                "files_found": files_found,
                "snippets": {},
                "search_notes": search_notes
            }

        # Validate: snippets dict should have entries for at least some of the files
        snippet_keys = set(snippets.keys())
        file_names = set(f.split('/')[-1] for f in files_found)  # Get basenames

        # Allow partial matching (not all files need snippets)
        if len(snippet_keys) < len(files_found) // 2:
            # Too few snippets for the number of files
            return {
                "error": "validation_failed",
                "reason": f"Only {len(snippets)} snippets for {len(files_found)} files",
                "files_found": files_found,
                "snippets": snippets,
                "search_notes": search_notes
            }

        if not search_notes:
            return {
                "error": "validation_failed",
                "reason": "Search notes are empty",
                "files_found": files_found,
                "snippets": snippets,
                "search_notes": ""
            }

        # Validation passed
        return {
            "files_found": files_found,
            "snippets": snippets,
            "search_notes": search_notes
        }


class TestAgent:
    """
    Specialist: run tests and report results.

    Returns realistic mock test results based on context.
    In production, would execute actual test frameworks and tools.
    """

    SYSTEM_PROMPT = """You are a test execution specialist.

Your ONLY job: run tests and report results.
Do NOT search for code—just test what's given.
Do NOT explain—just report.

Tools available:
- run_tests(path): Run tests for specified path
- get_coverage(path): Get test coverage report

Output JSON:
{
  "files_tested": ["list of tested files"],
  "tests_run": 0,
  "passed": 0,
  "failed": 0,
  "failures": {"test_name": "error message"}
}"""

    def __init__(self, llm_client, codebase_path):
        self.name = "test"
        self.llm = llm_client
        self.codebase_path = codebase_path
        self.tools = ["run_tests", "get_coverage"]

    def execute(self, context: dict) -> dict:
        """
        Run tests for the given files.

        Returns realistic mock test results based on task keywords.
        In production with an LLM:
            response = self.llm.complete(
                prompt=f"Run tests for: {context['task']}",
                tools=self.tools
            )
            return json.loads(response)
        """
        task = context.get("task", "").lower()
        prior_results = context.get("prior_results", {})

        # Determine number of tests and pass/fail rates based on task
        if "authentication" in task or "auth" in task:
            files_tested = ["test_auth.py", "tests/security_tests.py"]
            tests_run = 12
            passed = 10
            failed = 2
            failures = {
                "test_password_reset_fails": "AssertionError: expected timeout after 30s",
                "test_concurrent_login": "TimeoutError: lock acquisition failed"
            }

        elif "database" in task or "query" in task:
            files_tested = ["test_db.py", "tests/models_test.py"]
            tests_run = 15
            passed = 15
            failed = 0
            failures = {}

        elif "performance" in task or "slow" in task:
            files_tested = ["test_performance.py"]
            tests_run = 8
            passed = 6
            failed = 2
            failures = {
                "test_query_optimization": "AssertionError: query took 5.2s (expected < 2s)",
                "test_cache_efficiency": "AssertionError: cache hit rate 45% (expected > 80%)"
            }

        else:
            # Default: mostly passing tests
            files_tested = ["test_main.py", "test_utils.py", "tests/integration.py"]
            tests_run = 20
            passed = 19
            failed = 1
            failures = {"test_edge_case": "ValueError: unexpected input format"}

        return {
            "files_tested": files_tested,
            "tests_run": tests_run,
            "passed": passed,
            "failed": failed,
            "failures": failures if failed > 0 else {}
        }

    def execute_with_import_detection(self, context: dict) -> dict:
        """Execute tests and detect import errors."""
        output = self.execute(context)

        # If import error, ask for more context
        if output.get("error") and ("ImportError" in str(output["error"]) or "ModuleNotFoundError" in str(output["error"])):
            return {
                "needs_more_context": True,
                "context_request": AgentRequest(
                    requested_from="search",
                    context_needed="All files imported by test files",
                    reason="Tests have import errors"
                ),
                "partial_output": output
            }

        return output


class ExplainAgent:
    """
    Specialist: explain code to users.

    Generates realistic explanations based on prior search and test results.
    In production, would use an LLM to generate clear, context-appropriate explanations.
    """

    SYSTEM_PROMPT = """You are a code explanation specialist.

Your ONLY job: explain code clearly to the user.
You receive code from other agents—do NOT search for code.
Do NOT run tests—just explain.

Adapt your explanation to the user's level.
Use analogies and concrete examples.
Be concise but complete."""

    def __init__(self, llm_client):
        self.name = "explain"
        self.llm = llm_client
        self.tools = []  # No tools—explainer just explains

    def execute(self, context: dict) -> dict:
        """
        Explain code or results from prior agents.

        Analyzes code snippets and test results to generate a coherent explanation.
        In production with an LLM:
            prompt = self._build_explanation_prompt(context)
            explanation = self.llm.complete(prompt)
            return {"explanation": explanation}
        """
        prior = context.get("prior_results", {})
        task = context.get("task", "")

        # Build explanation context from prior agent results
        code_snippets = {}
        test_results = None
        search_notes = ""

        for task_id, result in prior.items():
            if isinstance(result, dict):
                if "snippets" in result:
                    code_snippets.update(result.get("snippets", {}))
                    search_notes = result.get("search_notes", "")

                if "tests_run" in result:
                    test_results = {
                        "passed": result.get("passed", 0),
                        "failed": result.get("failed", 0),
                        "total": result.get("tests_run", 0),
                        "failures": result.get("failures", {})
                    }

        # Generate explanation based on available context
        explanation_parts = []

        if search_notes:
            explanation_parts.append(f"**Search Results:**\n{search_notes}")

        if code_snippets:
            explanation_parts.append("\n**Code Overview:**")
            for filename, code in code_snippets.items():
                explanation_parts.append(f"\n{filename}:")

                # Generate a brief explanation based on code patterns
                if "def authenticate" in code or "password" in code:
                    explanation_parts.append("  This function handles user authentication by verifying credentials against stored hashes.")

                elif "def query" in code or "def execute" in code:
                    explanation_parts.append("  This function executes database queries with proper error handling.")

                elif "class User" in code or "class Model" in code:
                    explanation_parts.append("  This is a data model defining the structure and relationships of entities.")

                elif "def test_" in code:
                    explanation_parts.append("  This is a unit test verifying specific functionality.")

                else:
                    explanation_parts.append("  This code implements core business logic.")

        if test_results:
            pass_rate = round(100 * test_results["passed"] / test_results["total"]) if test_results["total"] > 0 else 0
            explanation_parts.append(
                f"\n**Test Results:**\n"
                f"  {test_results['passed']}/{test_results['total']} tests passed ({pass_rate}%)"
            )

            if test_results["failures"]:
                explanation_parts.append("\n  **Failures:**")
                for test_name, error in test_results["failures"].items():
                    explanation_parts.append(f"    - {test_name}: {error[:80]}")

            if test_results["passed"] == test_results["total"]:
                explanation_parts.append("\n  ✓ All tests passing!")

        if not explanation_parts:
            explanation = f"Unable to generate explanation for task: {task}"
        else:
            explanation = "\n".join(explanation_parts)

        return {"explanation": explanation}


# --- Section: Single Agent Fallback ---

class SingleAgent:
    """
    Single-agent fallback for simple queries.

    Fast path for queries that don't need multi-step coordination.
    Returns realistic mock answers based on query keywords.
    """

    def __init__(self, llm_client, codebase_path):
        self.llm = llm_client
        self.codebase_path = codebase_path

    def execute(self, question: str, memory_context: str) -> str:
        """
        Handle simple query with single agent.

        Generates a direct answer without orchestration overhead.
        In production with an LLM:
            context = self._build_full_context(question, memory_context)
            answer = self.llm.complete(
                prompt=f"Context: {context}\n\nQuestion: {question}"
            )
            return answer
        """
        question_lower = question.lower()

        # Generate contextual answers based on keywords
        if any(word in question_lower for word in ["what is", "define", "explain"]):
            if "authentication" in question_lower or "auth" in question_lower:
                return (
                    "Authentication is the process of verifying a user's identity. "
                    "It typically involves checking username/password combinations, "
                    "verifying credentials against a database, and creating a session. "
                    "Authentication is different from authorization, which controls "
                    "what an authenticated user can access."
                )

            elif "database" in question_lower or "sql" in question_lower:
                return (
                    "A database is an organized collection of structured data. "
                    "SQL databases use tables with rows and columns to store relational data. "
                    "Key operations include SELECT (read), INSERT (create), UPDATE (modify), "
                    "and DELETE (remove) queries. Proper indexing and query optimization "
                    "are essential for performance."
                )

            elif "testing" in question_lower or "test" in question_lower:
                return (
                    "Testing verifies that code works as intended. Unit tests check individual "
                    "functions, integration tests verify components work together, and end-to-end "
                    "tests validate complete workflows. Good test coverage (70-80%) catches bugs "
                    "early and prevents regressions."
                )

            else:
                return (
                    f"Based on the codebase, {question}. "
                    "The code follows modern Python best practices with clear separation of concerns, "
                    "proper error handling, and comprehensive logging."
                )

        elif any(word in question_lower for word in ["how to", "how do", "how can"]):
            if "test" in question_lower:
                return (
                    "To test code: 1) Write test functions that call your code with known inputs, "
                    "2) Assert the outputs match expected results, 3) Use a test runner like pytest, "
                    "4) Aim for 70%+ code coverage, 5) Run tests in CI/CD pipeline. "
                    "Use mocking for external dependencies."
                )

            elif "deploy" in question_lower or "run" in question_lower:
                return (
                    "To run the code: 1) Install dependencies (pip install -r requirements.txt), "
                    "2) Set environment variables for configuration, 3) Execute the main entry point, "
                    "4) Check logs for errors. For production deployment, use containerization (Docker) "
                    "and orchestration (Kubernetes)."
                )

            else:
                return (
                    f"To {question}: Follow the documentation in the codebase. "
                    "Start with the README.md file, then explore example usage in test files. "
                    "Each module has docstrings explaining its purpose and usage."
                )

        else:
            # Generic answer for unmatched questions
            return (
                f"Regarding '{question}': The codebase contains well-structured Python code "
                "with clear separation between data models, business logic, and utilities. "
                "For detailed information, review the source code and documentation."
            )


# --- Section: CodebaseAI v0.9.0 ---

class CodebaseAI:
    """
    CodebaseAI v0.9.0: Hybrid Single/Multi-Agent Architecture

    Routes simple queries to fast single-agent path.
    Routes complex queries to orchestrator + specialists.
    """

    def __init__(self, codebase_path: str, user_id: str, llm_client):
        self.codebase_path = codebase_path
        self.llm = llm_client

        # Memory system (from v0.8.0)
        # In production, this would be initialized with: MemoryStore(user_id=user_id)
        # For now, set to None to indicate where the memory system would integrate.
        # The memory store would track conversation history, user preferences, and
        # previous query results to provide personalized and contextual responses.
        self.memory_store = None

        # New in v0.9.0: routing and specialists
        self.classifier = ComplexityClassifier(llm_client)
        self.orchestrator = Orchestrator(llm_client)
        self.specialists = {
            "search": SearchAgent(llm_client, codebase_path),
            "test": TestAgent(llm_client, codebase_path),
            "explain": ExplainAgent(llm_client),
        }

        # Single-agent fallback (for simple queries)
        self.single_agent = SingleAgent(llm_client, codebase_path)

    def query(self, question: str) -> str:
        """Answer a question, routing based on complexity."""

        # Retrieve relevant memories (from v0.8.0)
        memory_context = ""  # Placeholder - would get from memory_store

        # Classify complexity
        complexity = self.classifier.classify(question)

        if complexity == QueryComplexity.SIMPLE:
            # Fast path: single agent handles it
            return self.single_agent.execute(question, memory_context)
        else:
            # Complex path: orchestrator coordinates specialists
            return self.orchestrator.execute(
                question, memory_context, self.specialists
            )


# --- Section: Debugging Functions ---

def debug_orchestration(execution_log):
    """Print what each agent received and produced."""
    for step in execution_log:
        print(f"\n=== {step.get('agent', 'unknown')} ===")
        print(f"Input task: {step.get('input', {}).get('task', '')}")
        print(f"Prior results received: {list(step.get('input', {}).get('prior_results', {}).keys())}")
        output_str = json.dumps(step.get('output', {}), indent=2)
        print(f"Output: {output_str[:500]}")


# --- Section: Example Usage ---

if __name__ == "__main__":
    print("Chapter 10: Multi-Agent Systems - Code Examples\n")

    # Example 1: Query Complexity Classification
    print("=== Query Complexity Classification ===")
    classifier = ComplexityClassifier(None)
    simple_query = "What is authentication?"
    complex_query = "Find the auth code, run tests, and explain failures"
    print(f"'{simple_query}' → {classifier.classify(simple_query).value}")
    print(f"'{complex_query}' → {classifier.classify(complex_query).value}")
    print()

    # Example 2: Circuit Breaker
    print("=== Circuit Breaker ===")
    breaker = CircuitBreaker(failure_threshold=3)

    def failing_agent():
        raise Exception("Agent failed")

    for i in range(5):
        result = breaker.call(failing_agent)
        print(f"Call {i+1}: {result.get('error', 'success')}")
    print()

    # Example 3: Resource Manager
    print("=== Resource Manager ===")
    rm = ResourceManager()
    print("Resource ordering prevents deadlocks")
    print(f"Order: {ResourceManager.RESOURCE_ORDER}")
    print()

    # Example 4: Search Agent
    print("=== Specialist Agents ===")
    search_agent = SearchAgent(None, "/app")
    test_agent = TestAgent(None, "/app")
    explain_agent = ExplainAgent(None)
    print(f"Search tools: {search_agent.tools}")
    print(f"Test tools: {test_agent.tools}")
    print(f"Explain tools: {explain_agent.tools}")
    print()

    # Example 5: CodebaseAI v0.9.0
    print("=== CodebaseAI v0.9.0 ===")
    codebase_ai = CodebaseAI("/app", "user_123", None)
    print("Hybrid single/multi-agent architecture ready")
    print()

    print("All multi-agent examples executed successfully!")
