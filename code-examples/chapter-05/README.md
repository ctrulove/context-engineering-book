# Chapter 5: Managing Conversation History

Code examples for within-session conversation management, memory strategies, and topic tracking.

## File

**`conversation_history.py`** (573 lines) — Standard library only

## Key Classes

| Class | Purpose |
|-------|---------|
| `SlidingWindowMemory` | Fixed-size message window with token-aware truncation |
| `SummarizingMemory` | Compresses old messages into summaries when budget is exceeded |
| `TieredMemory` | Three tiers: key facts (always kept), recent messages, summaries |
| `TopicTracker` | Detects topic shifts and manages context transitions |
| `ConversationManager` | Orchestrates history, topics, and context assembly |
| `ConversationalCodebaseAI` | **CodebaseAI v0.4.0** — tiered memory + topic tracking |
| `DecisionTracker` | Records and retrieves decisions with rationale and confidence |
| `BoundedMemory` | Demonstrates the engineering principle of bounded resources |

## Running

```bash
python conversation_history.py
```

Runs examples of all three memory strategies, topic tracking, and decision tracking.

## CodebaseAI Version

**v0.4.0** — Adds tiered conversation memory and within-session topic tracking. See Chapter 9 for cross-session persistence.
