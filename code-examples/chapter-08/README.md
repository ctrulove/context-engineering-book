# Chapter 8: Tool Use and Function Calling

Code examples for tool design, caching, rate limiting, agentic loops, and Model Context Protocol (MCP).

## Files

**`tool_use.py`** (614 lines) — Standard library only
**`codebase_mcp_server.py`** (186 lines) — Requires `mcp` package

## Dependencies

For the MCP server only:

```bash
pip install mcp anthropic
```

## Key Classes (tool_use.py)

| Class | Purpose |
|-------|---------|
| `ToolResult` | Standardized tool execution result with success/error handling |
| `CodebaseTools` | Core tools: read_file, search_code, list_files with security checks |
| `DynamicToolRegistry` | Runtime tool registration with schema validation |
| `CachingToolExecutor` | TTL-based caching layer for tool results |
| `ToolRateLimiter` | Per-tool rate limiting (requests per window) |
| `TieredToolExecutor` | 4-tier permission model: safe → moderate → sensitive → dangerous |
| `ControlledAgenticLoop` | Planning-aware agent loop with tool traces and budget limits |
| `ToolTrace` / `TracedToolExecutor` | Tool execution tracing for debugging and observability |
| `AgenticCodebaseAI` | **CodebaseAI v0.7.0** — full agentic loop with tool use |

## MCP Server (codebase_mcp_server.py)

A complete Model Context Protocol server that exposes codebase access to any MCP-compatible client:

| Tool | Purpose |
|------|---------|
| `read_file` | Read source files with path traversal protection |
| `search_code` | Regex search across project files |
| `list_files` | Directory listing with depth control |

Configure in `claude_desktop_config.json`:

```json
{
    "mcpServers": {
        "codebase": {
            "command": "python",
            "args": ["path/to/codebase_mcp_server.py"],
            "env": {"PROJECT_ROOT": "/your/project"}
        }
    }
}
```

## Running

```bash
# Tool use examples
python tool_use.py

# MCP server (runs on stdio, connect via MCP client)
python codebase_mcp_server.py
```

## CodebaseAI Version

**v0.7.0** — Adds agentic tool loop with planning, caching, rate limiting, and permission tiers.
