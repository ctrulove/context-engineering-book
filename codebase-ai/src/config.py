"""
Configuration management for CodebaseAI.

This module handles loading configuration from environment variables
and provides sensible defaults. As we evolve the project through
the book, we'll add more configuration options here.
"""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    """Configuration for CodebaseAI."""

    # API Configuration
    anthropic_api_key: str
    model: str = "claude-sonnet-4-20250514"
    max_tokens: int = 4096

    # Context Configuration (we'll expand this in later chapters)
    max_context_tokens: int = 100_000  # Conservative default

    # Logging (expanded in Chapter 3)
    log_level: str = "INFO"
    log_file: str | None = None

    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables."""
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY environment variable is required. "
                "Get your API key from https://console.anthropic.com/"
            )

        return cls(
            anthropic_api_key=api_key,
            model=os.getenv("CODEBASE_AI_MODEL", "claude-sonnet-4-20250514"),
            max_tokens=int(os.getenv("CODEBASE_AI_MAX_TOKENS", "4096")),
            max_context_tokens=int(os.getenv("CODEBASE_AI_MAX_CONTEXT", "100000")),
            log_level=os.getenv("CODEBASE_AI_LOG_LEVEL", "INFO"),
            log_file=os.getenv("CODEBASE_AI_LOG_FILE"),
        )


def load_config() -> Config:
    """
    Load configuration, attempting to load from .env file first.

    This is the main entry point for getting configuration.
    """
    # Try to load .env file if python-dotenv is available
    try:
        from dotenv import load_dotenv

        # Look for .env in current directory and parent directories
        env_path = Path(".env")
        if not env_path.exists():
            env_path = Path(__file__).parent.parent / ".env"

        if env_path.exists():
            load_dotenv(env_path)
    except ImportError:
        # python-dotenv not installed, rely on actual environment variables
        pass

    return Config.from_env()
