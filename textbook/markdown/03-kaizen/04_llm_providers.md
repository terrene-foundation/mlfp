# Chapter 4: LLM Providers

## Overview

Kaizen works with several LLM providers: Anthropic, Google, OpenAI, and Ollama for models on your own computer. You choose a model by name and keep the key in your environment. This chapter covers how Kaizen finds the provider from the model name, how to choose one yourself, how API keys are read, and how cost is estimated.

All examples except the last step run without a real API key. Creating an adapter does not contact the provider.

## Prerequisites

- Completed Chapters 1-3
- Kaizen Agents installed (`pip install kaizen-agents`)
- Understanding of environment variables

## Concepts

### Provider Detection

`get_adapter_for_model()` picks the provider from the start of the model name:

| Model Name    | Provider  | Required API Key                     |
| ------------- | --------- | ------------------------------------ |
| `claude-*`    | Anthropic | `ANTHROPIC_API_KEY`                  |
| `gemini-*`    | Google    | `GOOGLE_API_KEY` or `GEMINI_API_KEY` |
| anything else | OpenAI    | `OPENAI_API_KEY`                     |

Some names do not show the provider. Then use `get_adapter()` and name the provider: `"openai"`, `"anthropic"`, `"google"` or `"ollama"`. Ollama needs no key.

### Keys Stay in the Environment

Put model names and API keys in a `.env` file. The adapter reads the key when you create it:

```python
import os
from dotenv import load_dotenv
load_dotenv()  # Reads the .env file

from kaizen_agents.delegate.adapters import get_adapter, get_adapter_for_model
```

List `.env` in `.gitignore`, so that your keys are never committed.

### Cost Estimation

With a budget, Delegate estimates cost from a built-in table of US dollars per 1 million tokens. The first matching prefix is used:

| Model Prefix | Input Cost | Output Cost |
| ------------ | ---------- | ----------- |
| `claude-`    | $3.00      | $15.00      |
| `gpt-4o`     | $2.50      | $10.00      |
| `gpt-4`      | $30.00     | $60.00      |
| `gpt-5`      | $10.00     | $30.00      |
| `o1`         | $15.00     | $60.00      |
| `o3`         | $12.00     | $48.00      |
| `o4`         | $12.00     | $48.00      |
| `gemini-`    | $1.25      | $5.00       |
| other names  | $3.00      | $15.00      |

These are rough figures for budgets. Real prices change, so check your bill.

## Key API

| Method / Property                                 | Parameters                               | Returns                | Description                               |
| ------------------------------------------------- | ---------------------------------------- | ---------------------- | ----------------------------------------- |
| `get_adapter_for_model(model, provider, api_key)` | `model: str`; the others are optional    | `StreamingChatAdapter` | Choose the adapter from the model name    |
| `get_adapter(provider, model, api_key, base_url)` | `provider: str`; the others are optional | `StreamingChatAdapter` | Create the adapter for a named provider   |
| `load_dotenv()`                                   | --                                       | `bool`                 | Load the `.env` file into the environment |
| `os.environ.get("DEFAULT_LLM_MODEL")`             | --                                       | `str` or `None`        | The model your agents use                 |

## Code Walkthrough

### Step 1: Model from Environment

```python
model = os.environ.get("DEFAULT_LLM_MODEL", "offline-demo")
assert len(model) > 0
```

`"offline-demo"` is only a label for when no model is configured.

### Step 2: Provider Detection

The model names below are made up. The placeholder key lets us create the adapter, and nothing is sent to the provider.

```python
def provider_class(model_name: str) -> str:
    """Name of the adapter class chosen for a model name."""
    adapter = get_adapter_for_model(model_name, api_key="placeholder")
    return type(adapter).__name__

assert provider_class("claude-example") == "AnthropicStreamAdapter"
assert provider_class("gemini-example") == "GoogleStreamAdapter"
assert provider_class("gpt-example") == "OpenAIStreamAdapter"
assert provider_class("my-own-model") == "OpenAIStreamAdapter"  # The fallback
```

### Step 3: Choose the Provider Yourself

```python
local = get_adapter("ollama", model="my-own-model")
assert type(local).__name__ == "OllamaStreamAdapter"

try:
    get_adapter("no-such-provider")
    assert False, "Unknown provider should raise ValueError"
except ValueError as e:
    assert "Supported providers: openai, anthropic, google, ollama" in str(e)
```

### Step 4: Missing Keys Fail Early

```python
saved_key = os.environ.pop("ANTHROPIC_API_KEY", None)  # Hide it for this check
try:
    get_adapter_for_model("claude-example")
    assert False, "A missing key should raise ValueError"
except ValueError as e:
    assert "ANTHROPIC_API_KEY" in str(e)
finally:
    if saved_key is not None:
        os.environ["ANTHROPIC_API_KEY"] = saved_key
```

You get a clear error when you create the adapter, not later in the middle of a request.

### Step 5: Use the Adapter

This step needs a real model and its key in your `.env` file.

```python
from kaizen_agents import Delegate

delegate = Delegate(model=model, adapter=get_adapter_for_model(model))
```

## Common Mistakes

| Mistake                                | Problem                                         | Fix                                         |
| -------------------------------------- | ----------------------------------------------- | ------------------------------------------- |
| Writing a model name in the code       | Breaks when the provider retires it             | Use `os.environ.get("DEFAULT_LLM_MODEL")`   |
| Creating a Delegate without an adapter | The OpenAI adapter is used for every model name | Pass `adapter=get_adapter_for_model(model)` |
| Forgetting `load_dotenv()`             | Values from `.env` are missing                  | Always call `load_dotenv()` first           |
| Committing `.env` to git               | API keys leak into the history                  | Add `.env` to `.gitignore`                  |
| Model and key from different providers | `ValueError` about a missing key                | Set the key that matches the model name     |

## Exercises

1. **Key Finder**: Write a function that returns the name of the API key variable for a given model name. Test it with at least five different model names.

2. **Cost Calculator**: Write a function that estimates the cost for a given model, prompt token count, and completion token count. Test it with several model prefixes and check the math by hand.

3. **Security Audit**: Scan a Python file for hardcoded API keys, for example strings that start with `sk-`. Report any findings.

## Key Takeaways

- `get_adapter_for_model()` finds the provider from the model name: `claude-` is Anthropic, `gemini-` is Google, and everything else is OpenAI.
- `get_adapter()` lets you name the provider yourself, including Ollama.
- API keys come from environment variables. A missing key raises `ValueError` when the adapter is created.
- `.env` files must be in `.gitignore`, never committed.
- Cost estimates use a built-in price table. They are for budgets, not billing.

## Next Chapter

Chapter 5: Cost Tracking -- Track LLM costs and enforce budget limits on agents. Open the script [05_cost_tracking.py](../../python/03-kaizen/05_cost_tracking.py).
