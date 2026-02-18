"""
Chapter 8: CodebaseAI MCP Server

A Model Context Protocol server that provides codebase access
to any MCP-compatible client (Claude Code, Cursor, VS Code, etc.)

Run locally:  python codebase_mcp_server.py
Configure in: claude_desktop_config.json or .cursor/mcp.json

Configuration example:
{
    "mcpServers": {
        "codebase": {
            "command": "python",
            "args": ["path/to/codebase_mcp_server.py"],
            "env": {"PROJECT_ROOT": "/your/project"}
        }
    }
}
"""

from pathlib import Path
import asyncio
import fnmatch
import os
import re
import sys

try:
    from mcp.server import Server
    from mcp.types import Tool, TextContent
except ImportError:
    print("Error: The 'mcp' package is required to run this MCP server.")
    print("Install with: pip install mcp")
    print("\nThis file is an MCP server — it's meant to be run as a persistent process")
    print("by an MCP-compatible client (Claude Code, Cursor, VS Code, etc.),")
    print("not as a standalone script like the other chapter examples.")
    sys.exit(1)

# Initialize the MCP server with a descriptive name
server = Server("codebase-context")

# Configuration
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", ".")).resolve()
ALLOWED_EXTENSIONS = {".py", ".js", ".ts", ".md", ".json", ".yaml", ".yml", ".toml"}
MAX_FILE_SIZE = 50_000  # characters — matches CodebaseTools implementation


@server.tool()
async def read_file(path: str) -> list[TextContent]:
    """
    Read a source file from the project.

    Use when you need to see the implementation of a specific function,
    check configuration, or verify file contents before suggesting changes.

    Returns file contents as text. Errors if file doesn't exist,
    is outside the project, or is a binary file.

    Args:
        path: File path relative to project root (e.g., "src/auth.py")
    """
    target = (PROJECT_ROOT / path).resolve()

    # Security: must be within project
    try:
        target.relative_to(PROJECT_ROOT)
    except ValueError:
        return [TextContent(type="text", text=f"Error: Path '{path}' is outside the project directory.")]

    if target.suffix not in ALLOWED_EXTENSIONS:
        return [TextContent(type="text", text=f"Error: File type '{target.suffix}' not allowed. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}")]

    if not target.is_file():
        return [TextContent(type="text", text=f"Error: File not found: {path}. Use list_files to see available files.")]

    try:
        content = target.read_text()
        if len(content) > MAX_FILE_SIZE:
            content = content[:MAX_FILE_SIZE] + f"\n\n[Truncated at {MAX_FILE_SIZE} chars — {len(content)} total]"
        return [TextContent(type="text", text=f"=== {path} ===\n{content}\n=== End {path} ===")]
    except UnicodeDecodeError:
        return [TextContent(type="text", text=f"Error: '{path}' appears to be a binary file.")]


@server.tool()
async def search_code(
    query: str,
    file_pattern: str = "*",
    max_results: int = 10
) -> list[TextContent]:
    """
    Search for code matching a text pattern across the project.

    Use to find where something is implemented, locate specific
    functions or classes, or discover how features work.

    Do NOT use for reading specific files (use read_file instead).

    Args:
        query: Text pattern to search for (supports regex)
        file_pattern: Glob pattern to filter files (e.g., "*.py", "tests/*.py")
        max_results: Maximum results to return (1-50, default 10)
    """
    max_results = max(1, min(50, max_results))
    results = []

    try:
        pattern = re.compile(query, re.IGNORECASE)
    except re.error:
        # Fall back to literal search if regex is invalid
        pattern = re.compile(re.escape(query), re.IGNORECASE)

    for file_path in PROJECT_ROOT.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.suffix not in ALLOWED_EXTENSIONS:
            continue
        if not fnmatch.fnmatch(file_path.name, file_pattern):
            continue
        # Skip hidden directories and common noise
        if any(part.startswith('.') for part in file_path.relative_to(PROJECT_ROOT).parts):
            continue
        if any(part in ('node_modules', '__pycache__', '.git', 'venv') for part in file_path.parts):
            continue

        try:
            content = file_path.read_text()
            for i, line in enumerate(content.splitlines(), 1):
                if pattern.search(line):
                    rel_path = file_path.relative_to(PROJECT_ROOT)
                    results.append(f"{rel_path}:{i}: {line.strip()}")
                    if len(results) >= max_results:
                        break
        except (UnicodeDecodeError, PermissionError):
            continue

        if len(results) >= max_results:
            break

    if not results:
        return [TextContent(type="text", text=f"No matches found for '{query}' in {file_pattern} files.")]

    header = f"=== Search: '{query}' ({len(results)} results) ===\n"
    body = "\n".join(results)
    return [TextContent(type="text", text=header + body)]


@server.tool()
async def list_files(
    directory: str = ".",
    pattern: str = "*",
    max_depth: int = 3
) -> list[TextContent]:
    """
    List files in the project directory tree.

    Use to understand project structure, find files before reading them,
    or discover what's available in a directory.

    Args:
        directory: Directory relative to project root (default: root)
        pattern: Glob pattern to filter files (e.g., "*.py")
        max_depth: Maximum directory depth to traverse (1-5, default 3)
    """
    target = (PROJECT_ROOT / directory).resolve()

    try:
        target.relative_to(PROJECT_ROOT)
    except ValueError:
        return [TextContent(type="text", text=f"Error: Directory '{directory}' is outside the project.")]

    if not target.is_dir():
        return [TextContent(type="text", text=f"Error: '{directory}' is not a directory.")]

    max_depth = max(1, min(5, max_depth))
    files = []

    for path in sorted(target.rglob(pattern)):
        if not path.is_file():
            continue
        rel = path.relative_to(PROJECT_ROOT)
        if len(rel.parts) > max_depth + 1:
            continue
        if any(part.startswith('.') or part in ('node_modules', '__pycache__', 'venv') for part in rel.parts):
            continue
        files.append(str(rel))

    if not files:
        return [TextContent(type="text", text=f"No files matching '{pattern}' in '{directory}'.")]

    return [TextContent(type="text", text=f"=== Files ({len(files)}) ===\n" + "\n".join(files))]


if __name__ == "__main__":
    asyncio.run(server.run_stdio())
