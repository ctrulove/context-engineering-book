#!/usr/bin/env python3
"""
Chapter 1: Simple Code Query

This is CodebaseAI at its simplest: paste code, ask a question, get an answer.

This example demonstrates:
- The basic "vibe coding" approach many people start with
- How context (the code) affects the AI's response
- The foundation we'll build on throughout the book

Run this example:
    python examples/ch01_simple_query.py

Make sure you have ANTHROPIC_API_KEY set in your environment or .env file.
"""

import sys
from pathlib import Path

# Add parent directory to path so we can import from src
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.client import CodebaseAI


def main():
    # Initialize the client
    print("Initializing CodebaseAI...")
    ai = CodebaseAI()

    # Example 1: A simple function
    simple_code = '''
def calculate_total(items):
    total = 0
    for item in items:
        total += item["price"] * item["quantity"]
    return total
'''

    print("\n" + "=" * 60)
    print("Example 1: Understanding a simple function")
    print("=" * 60)
    print(f"\nCode:\n{simple_code}")

    question = "What does this function do, and what would happen if an item is missing the 'price' key?"

    print(f"Question: {question}\n")
    response = ai.ask(question, simple_code)

    print(f"Answer:\n{response.content}")
    print(f"\n[Tokens used: {response.input_tokens} in, {response.output_tokens} out]")

    # Example 2: A more complex piece of code
    complex_code = '''
class UserCache:
    def __init__(self, max_size=100):
        self._cache = {}
        self._max_size = max_size
        self._access_order = []

    def get(self, user_id):
        if user_id in self._cache:
            self._access_order.remove(user_id)
            self._access_order.append(user_id)
            return self._cache[user_id]
        return None

    def set(self, user_id, data):
        if user_id in self._cache:
            self._access_order.remove(user_id)
        elif len(self._cache) >= self._max_size:
            oldest = self._access_order.pop(0)
            del self._cache[oldest]
        self._cache[user_id] = data
        self._access_order.append(user_id)
'''

    print("\n" + "=" * 60)
    print("Example 2: Understanding a caching implementation")
    print("=" * 60)
    print(f"\nCode:\n{complex_code}")

    question = "What caching strategy does this implement? Are there any potential issues with this implementation?"

    print(f"Question: {question}\n")
    response = ai.ask(question, complex_code)

    print(f"Answer:\n{response.content}")
    print(f"\n[Tokens used: {response.input_tokens} in, {response.output_tokens} out]")

    # Example 3: Demonstrate the limitation (foreshadowing Chapter 2)
    print("\n" + "=" * 60)
    print("Example 3: A question without code context")
    print("=" * 60)

    question = "What's wrong with the get() method in the UserCache class?"

    print(f"Question (no code provided): {question}\n")
    response = ai.ask(question)  # No code context!

    print(f"Answer:\n{response.content}")
    print(f"\n[Tokens used: {response.input_tokens} in, {response.output_tokens} out]")

    print("\n" + "=" * 60)
    print("Key Insight from Chapter 1:")
    print("=" * 60)
    print("""
Notice how the AI's answer in Example 3 is generic - it doesn't know
about YOUR UserCache class because we didn't provide it as context.

This is the core insight of context engineering: the AI only knows
what you put in its context window. In the next chapters, we'll learn
how to manage this context effectively.
""")


if __name__ == "__main__":
    main()
