"""
CodebaseAI Client - The core interface for asking questions about code.

This is the simplest version of CodebaseAI (Chapter 1 level):
- Paste code into context
- Ask a question
- Get an answer

As we progress through the book, this client will evolve to include:
- Chapter 3: Logging and debugging support
- Chapter 4: Sophisticated system prompts
- Chapter 5: Conversation history management
- Chapter 6: RAG for searching codebases
- Chapter 8: Tool use for file operations
- Chapter 9: Persistent memory
- Chapter 10: Multi-agent orchestration
- Chapter 11: Production hardening
"""

import anthropic
from dataclasses import dataclass
from typing import Iterator

from .config import Config, load_config


@dataclass
class Response:
    """A response from CodebaseAI."""

    content: str
    model: str
    input_tokens: int
    output_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __str__(self) -> str:
        return self.content


class CodebaseAI:
    """
    A simple AI assistant for understanding code.

    This is the Chapter 1 version: paste code, ask questions, get answers.
    We'll evolve this throughout the book.
    """

    # Default system prompt - we'll make this much more sophisticated in Chapter 4
    DEFAULT_SYSTEM_PROMPT = """You are CodebaseAI, a helpful assistant that answers questions about code.

When analyzing code:
1. Read the code carefully before answering
2. Be specific and reference line numbers or function names when relevant
3. If you're unsure about something, say so
4. Explain your reasoning

Keep responses clear and concise."""

    def __init__(self, config: Config | None = None):
        """
        Initialize CodebaseAI.

        Args:
            config: Configuration object. If None, loads from environment.
        """
        self.config = config or load_config()
        self.client = anthropic.Anthropic(api_key=self.config.anthropic_api_key)
        self.system_prompt = self.DEFAULT_SYSTEM_PROMPT

    def ask(self, question: str, code: str | None = None) -> Response:
        """
        Ask a question, optionally with code context.

        This is the simplest interface - just ask and get an answer.

        Args:
            question: The question to ask
            code: Optional code to include in the context

        Returns:
            Response object with the answer and token usage
        """
        # Build the user message
        if code:
            user_message = f"""Here is the code to analyze:

```
{code}
```

Question: {question}"""
        else:
            user_message = question

        # Make the API call
        response = self.client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=self.system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )

        # Extract the response — guard against empty or non-text content blocks.
        # The API can return tool_use, image, or other block types, so we check
        # explicitly for a text block before accessing .text.
        content = ""
        if response.content:
            first_block = response.content[0]
            if hasattr(first_block, "text"):
                content = first_block.text
            else:
                # Non-text block (e.g., tool_use) — fall back to string representation
                content = str(first_block)

        return Response(
            content=content,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    def ask_stream(
        self, question: str, code: str | None = None
    ) -> Iterator[str]:
        """
        Ask a question with streaming response.

        Useful for interactive applications where you want to show
        the response as it's generated.

        Args:
            question: The question to ask
            code: Optional code to include in the context

        Yields:
            Text chunks as they're generated
        """
        # Build the user message
        if code:
            user_message = f"""Here is the code to analyze:

```
{code}
```

Question: {question}"""
        else:
            user_message = question

        # Make the streaming API call
        with self.client.messages.stream(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=self.system_prompt,
            messages=[{"role": "user", "content": user_message}],
        ) as stream:
            for text in stream.text_stream:
                yield text


# Convenience function for quick usage
def ask(question: str, code: str | None = None) -> str:
    """
    Quick way to ask a question without creating a client.

    Example:
        >>> from codebase_ai import ask
        >>> answer = ask("What does this function do?", code="def hello(): print('hi')")
        >>> print(answer)
    """
    client = CodebaseAI()
    response = client.ask(question, code)
    return response.content
