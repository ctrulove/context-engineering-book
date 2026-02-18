# CodebaseAI

**A context engineering learning project from "Context Engineering: From Vibe Coder to Software Engineer"**

CodebaseAI is an AI-powered assistant for understanding and working with code. It starts simple and evolves throughout the book to demonstrate progressively more sophisticated context engineering techniques.

## What You'll Build

Throughout the book, CodebaseAI evolves from a simple "paste code and ask questions" tool into a production-ready system:

| Chapter | Feature | What You'll Learn |
|---------|---------|-------------------|
| 1 | Basic queries | Context fundamentals |
| 2 | Context limits | Window mechanics, context rot |
| 3 | Logging & debugging | Engineering mindset |
| 4 | System prompts | Prompt design as API contracts |
| 5 | Conversation history | State management |
| 6 | RAG pipeline | Retrieval and search |
| 7 | Compression | Doing more with less |
| 8 | Tool use | MCP and function calling |
| 9 | Memory | Persistence across sessions |
| 10 | Multi-agent | Orchestration patterns |
| 11 | Production | Scaling and reliability |
| 12-14 | Quality | Testing, debugging, security |

## Quick Start

### Prerequisites

- Python 3.11+
- An Anthropic API key ([get one here](https://console.anthropic.com/))

### Setup

1. **Clone or navigate to the project:**
   ```bash
   cd codebase-ai
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your API key:**
   ```bash
   cp .env.example .env
   # Edit .env and add your ANTHROPIC_API_KEY
   ```

5. **Run the first example:**
   ```bash
   python examples/ch01_simple_query.py
   ```

## Project Structure

```
codebase-ai/
├── src/                    # Core library code
│   ├── __init__.py
│   ├── client.py          # Main CodebaseAI client
│   └── config.py          # Configuration management
├── examples/              # Chapter examples
│   └── ch01_simple_query.py
├── tests/                 # Test files (added in Chapter 3)
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variable template
└── README.md             # This file
```

## Usage

### Basic Usage (Chapter 1)

```python
from src.client import CodebaseAI

# Initialize the client
ai = CodebaseAI()

# Ask about some code
code = '''
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)
'''

response = ai.ask("What's the time complexity of this function?", code)
print(response.content)
print(f"Tokens used: {response.total_tokens}")
```

### Quick One-Liner

```python
from src.client import ask

answer = ask("Explain this code", "def hello(): print('world')")
print(answer)
```

### Streaming Responses

```python
from src.client import CodebaseAI

ai = CodebaseAI()

for chunk in ai.ask_stream("Explain recursion", some_code):
    print(chunk, end="", flush=True)
```

## Configuration

CodebaseAI can be configured via environment variables or a `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | (required) | Your Anthropic API key |
| `CODEBASE_AI_MODEL` | `claude-sonnet-4-20250514` | Model to use |
| `CODEBASE_AI_MAX_TOKENS` | `4096` | Max output tokens |
| `CODEBASE_AI_MAX_CONTEXT` | `100000` | Max context tokens |
| `CODEBASE_AI_LOG_LEVEL` | `INFO` | Logging verbosity |

## Evolution Through the Book

This codebase intentionally starts simple. As you progress through the chapters:

- **Chapters 1-3**: Foundation - basic client, configuration, logging
- **Chapters 4-5**: Context management - better prompts, conversation history
- **Chapters 6-7**: Knowledge retrieval - RAG, compression
- **Chapters 8**: Actions - tool use and MCP
- **Chapters 9-10**: Intelligence - memory, multi-agent
- **Chapters 11-14**: Production - scaling, testing, security

Each chapter adds new capabilities while teaching both context engineering techniques AND software engineering principles.

## Running Examples

Each chapter has associated examples in the `examples/` directory:

```bash
# Chapter 1: Basic queries
python examples/ch01_simple_query.py

# More examples added as you progress through the book
```

## Running Tests (Chapter 3+)

Once you reach Chapter 3:

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/test_client.py
```

## License

MIT License - See LICENSE file for details.

## About the Book

**"Context Engineering: From Vibe Coder to Software Engineer"** teaches you how to build production-ready AI applications by understanding context engineering - the art and science of designing what information your AI sees.

Each chapter teaches both a context engineering technique AND the software engineering principles that make it work. CodebaseAI serves as the running example that evolves from a simple script to a production system.

---

*Built with Claude and the Anthropic API*
