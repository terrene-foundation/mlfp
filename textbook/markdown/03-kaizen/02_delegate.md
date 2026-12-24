# Chapter 2: Delegate

## Overview

Delegate is the primary entry point for autonomous AI execution in Kaizen. You give it a prompt. It calls the model, runs any tools the model asks for, and returns the answer. It offers a streaming interface (`run()`) and a synchronous one (`run_sync()`). This chapter covers how a Delegate connects to a model, its three layers of configuration, its typed events, and budgets.

All examples except the optional live example at the end run without an API key.

## Prerequisites

- Completed Chapter 1: Signatures
- Kaizen Agents installed (`pip install kaizen-agents`)
- Basic understanding of `async` and `await` in Python
- For the last step only: a `.env` file with `DEFAULT_LLM_MODEL` and that provider's API key

## Concepts

### Adapters

A Delegate sends every request through an adapter. There is one adapter per provider, and creating a provider adapter needs that provider's API key. `get_adapter_for_model()` chooses the right adapter from the model name.

An adapter is any object with a `stream_chat()` method that yields `StreamEvent` objects. So you can write a small one that replays a fixed reply. That is how this chapter runs without a key.

> **Important:** Always pass `adapter=`. Without it, Delegate uses the OpenAI adapter for every model name, and raises `ValueError` if `OPENAI_API_KEY` is not set.

### Progressive Disclosure

Delegate uses three layers of configuration. Start with the first and add more only when you need it:

| Layer                | What You Provide                        | What You Get               |
| -------------------- | --------------------------------------- | -------------------------- |
| Layer 1 (minimal)    | `model`, `adapter`                      | Basic AI execution         |
| Layer 2 (configured) | + `tools`, `system_prompt`, `max_turns` | Customized agent behavior  |
| Layer 3 (governed)   | + `budget_usd`                          | Cost tracking and a budget |

### The Event Stream

`Delegate.run()` is an async generator that yields typed events, not raw strings:

| Event Type        | When Yielded                   | Key Fields                   |
| ----------------- | ------------------------------ | ---------------------------- |
| `TextDelta`       | The next piece of text arrived | `text`                       |
| `ToolCallStart`   | A tool was called              | `call_id`, `name`            |
| `ToolCallEnd`     | A tool finished                | `call_id`, `name`, `result`  |
| `TurnComplete`    | The model finished responding  | `text`, `usage`              |
| `BudgetExhausted` | The estimate hit the budget    | `budget_usd`, `consumed_usd` |
| `ErrorEvent`      | An error occurred              | `error`, `details`           |

`usage` is a dictionary with the keys `prompt_tokens`, `completion_tokens` and `total_tokens`.

### Cost Estimation

With a budget, Delegate estimates cost from the start of the model name. Some of the prices it uses, in US dollars per 1 million tokens:

| Model Prefix | Input Cost (per 1M) | Output Cost (per 1M) |
| ------------ | ------------------- | -------------------- |
| `claude-`    | $3.00               | $15.00               |
| `gpt-4o`     | $2.50               | $10.00               |
| `gemini-`    | $1.25               | $5.00                |

These are rough figures for budgets, not billing data. Chapter 4 has the full table.

> **The budget is not a hard limit:** Delegate adds up the cost only after a run ends, so one run can spend more than `budget_usd`. The budget only stops the next run of the same Delegate. To cap real spending, also set a limit in your provider account.

> **Use a new Delegate for each task.** When you reuse one, every run adds the tokens of all earlier runs again. The estimate becomes too high, and the Delegate may refuse a run too early. But a new Delegate starts at zero, so its budget does not know what earlier tasks cost. Keep your own total, as in the script [05_cost_tracking.py](../../python/03-kaizen/05_cost_tracking.py).

## Key API

| Method / Property                                                       | Parameters    | Returns                         | Description                                 |
| ----------------------------------------------------------------------- | ------------- | ------------------------------- | ------------------------------------------- |
| `Delegate(model, adapter, tools, system_prompt, max_turns, budget_usd)` | all optional  | `Delegate`                      | Create a delegate                           |
| `get_adapter_for_model(model)`                                          | `model: str`  | `StreamingChatAdapter`          | Create the adapter for a model's provider   |
| `delegate.run(prompt)`                                                  | `prompt: str` | `AsyncGenerator[DelegateEvent]` | Streaming async execution                   |
| `delegate.run_sync(prompt)`                                             | `prompt: str` | `str`                           | Full text; raises `RuntimeError` on failure |
| `delegate.model`                                                        | --            | `str`                           | The model name in use                       |
| `delegate.tool_registry`                                                | --            | `ToolRegistry`                  | The tools the model can call                |
| `delegate.budget_usd`                                                   | --            | `float` or `None`               | The budget (`None` = unlimited)             |
| `delegate.consumed_usd`                                                 | --            | `float`                         | Estimated cost; too high after reuse        |
| `delegate.budget_remaining`                                             | --            | `float` or `None`               | Budget left, never below zero               |

## Code Walkthrough

### Step 1: A Scripted Adapter

This adapter stands in for a real model. It uses no network, no key and no money.

```python
from kaizen_agents.delegate.adapters import (
    StreamEvent,
    StreamingChatAdapter,
    get_adapter_for_model,
)

class ScriptedAdapter:
    """Replays one fixed reply. It stands in for a real model."""

    def __init__(self, words: list[str]) -> None:
        self.words = words

    async def stream_chat(self, messages, tools=None, **options):
        text = ""
        for word in self.words:
            text += word
            yield StreamEvent(event_type="text_delta", content=text, delta_text=word)
        usage = {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}
        yield StreamEvent(event_type="done", content=text, usage=usage)

scripted = ScriptedAdapter(["Kailash ", "runs ", "workflows."])
assert isinstance(scripted, StreamingChatAdapter)
```

### Step 2: Layer 1 -- Minimal Delegate

```python
import os
from dotenv import load_dotenv
load_dotenv()

from kaizen_agents import Delegate

model = os.environ.get("DEFAULT_LLM_MODEL", "offline-demo")

delegate = Delegate(model=model, adapter=scripted)

assert delegate.model == model
assert delegate.budget_usd is None  # No budget cap
```

Model names always come from the environment. `"offline-demo"` is only a label for when no model is configured.

### Step 3: Layer 2 -- Configured Delegate

```python
configured = Delegate(
    model=model,
    adapter=scripted,
    tools=[],
    system_prompt="You are a helpful code reviewer.",
    max_turns=20,
)

assert configured._config.max_turns == 20
assert configured.tool_registry.tool_names == []
```

To give the model real tools, pass a `ToolRegistry`. A list of tool names does not add any tools.

### Step 4: Layer 3 -- Governed Delegate

```python
governed = Delegate(model=model, adapter=scripted, budget_usd=5.0)

assert governed.budget_usd == 5.0
assert governed.consumed_usd == 0.0
assert governed.budget_remaining == 5.0
```

### Step 5: Read the Event Stream

```python
import asyncio

from kaizen_agents.delegate import (
    BudgetExhausted,
    DelegateEvent,
    ErrorEvent,
    TextDelta,
    TurnComplete,
)

async def ask(agent: Delegate, prompt: str) -> list[DelegateEvent]:
    """Print the reply as it arrives and return all the events."""
    events = []
    async for event in agent.run(prompt):
        events.append(event)
        if isinstance(event, TextDelta):
            print(event.text, end="")
        elif isinstance(event, TurnComplete):
            used = event.usage
            print(f"\nTokens: {used['prompt_tokens']} + {used['completion_tokens']}")
        elif isinstance(event, BudgetExhausted):
            print("Budget used up")
        elif isinstance(event, ErrorEvent):
            print(f"Error: {event.error}")
    return events

events = asyncio.run(ask(delegate, "What is Kailash?"))

assert [e.event_type for e in events] == ["text_delta"] * 3 + ["turn_complete"]
assert events[-1].text == "Kailash runs workflows."
```

If something goes wrong, `run()` yields an `ErrorEvent`. It does not raise an exception.

### Step 6: The Synchronous Shortcut

```python
answer = governed.run_sync("What is Kailash?")
assert answer == "Kailash runs workflows."
assert governed.consumed_usd > 0.0
```

`run_sync()` does not work inside a notebook, where an event loop is already running. There, use `async for event in delegate.run(...)`.

### Step 7: Budget Validation

```python
try:
    Delegate(model=model, adapter=scripted, budget_usd=-1.0)
    assert False, "Negative budget should raise ValueError"
except ValueError as e:
    assert "non-negative" in str(e).lower()

try:
    Delegate(model=model, adapter=scripted, budget_usd=float("inf"))
    assert False, "Infinite budget should raise ValueError"
except ValueError as e:
    assert "finite" in str(e).lower()
```

A budget must be finite and non-negative.

### Step 8: Model from Environment

```python
env_delegate = Delegate(adapter=scripted)
assert env_delegate.model == os.environ.get("DEFAULT_LLM_MODEL", "")
```

If you leave the model out, Delegate reads `DEFAULT_LLM_MODEL` itself.

### Step 9: Use a Real Model

This step needs `DEFAULT_LLM_MODEL` and its API key in your `.env` file. The call costs a small amount of money.

```python
live_model = os.environ["DEFAULT_LLM_MODEL"]

live = Delegate(
    model=live_model,
    adapter=get_adapter_for_model(live_model),
    budget_usd=0.10,
)
print(live.run_sync("In one short sentence, what is a workflow?"))
```

## Common Mistakes

| Mistake                           | Problem                                    | Fix                                                 |
| --------------------------------- | ------------------------------------------ | --------------------------------------------------- |
| Leaving out `adapter=`            | The OpenAI adapter is used for every model | Pass `adapter=get_adapter_for_model(model)`         |
| Hardcoding model names            | Breaks when the provider retires a model   | Use `os.environ.get("DEFAULT_LLM_MODEL")`           |
| Forgetting `load_dotenv()`        | Environment variables not loaded           | Call `load_dotenv()` before any `os.environ` access |
| Ignoring `BudgetExhausted` events | An empty answer with no explanation        | Always handle budget events in the event loop       |
| Reading `event.prompt_tokens`     | `TurnComplete` has no such field           | Read `event.usage["prompt_tokens"]`                 |
| Using `run()` without `async for` | `run()` is an async generator              | Use `async for`, or `run_sync()` in scripts         |

## Exercises

1. **Three Layers**: Create a Delegate at each of the three layers, using the scripted adapter. Verify the defaults at Layer 1, the configuration at Layer 2, and the budget properties at Layer 3.

2. **Budget Validation**: Test all invalid budget values: negative, infinity, NaN. Verify that each raises `ValueError` with an appropriate message.

3. **Cost Estimation**: Given a model prefix, calculate the estimated cost for 5000 prompt tokens and 2000 completion tokens. Change the scripted adapter to report these numbers, and compare your answer with `consumed_usd`.

## Key Takeaways

- Delegate is the primary entry point for AI execution, with three layers of configuration.
- An adapter connects the Delegate to a provider. Choose it with `get_adapter_for_model()`.
- `run()` yields typed events. `run_sync()` returns the full text.
- `budget_usd` turns on cost tracking and `BudgetExhausted` events. A single run can still go over the budget.
- Model names always come from environment variables, never hardcoded.
- A budget must be finite and non-negative. Zero is valid: the first run is refused.

## Next Chapter

[Chapter 3: Agent Configuration](03_agent_config.md) -- Configure the Kaizen framework with KaizenConfig and AgentManager.
