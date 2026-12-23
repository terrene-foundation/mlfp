# Chapter 3: Agent Configuration

## Overview

A `Kaizen` instance holds framework-wide settings and creates agents. This chapter covers its settings object (`KaizenConfig`), global defaults (`kaizen.configure()`), settings from environment variables, and `AgentManager`, which creates and tracks agents.

No model is called in this chapter, so you do not need an API key.

## Prerequisites

- Completed Chapters 1-2 (Signatures, Delegate)
- Understanding of Python dictionaries and keyword arguments

## Concepts

### Where Settings Come From

You can store settings in four places. If two of them set the same field, the stronger one wins. From weakest to strongest:

1. A configuration file, loaded with `kaizen.load_config_from_file()`
2. Environment variables, loaded with `kaizen.load_config_from_env()`
3. Global defaults, set with `kaizen.configure()`
4. A dictionary passed to `kaizen.get_resolved_config()`

`kaizen.get_resolved_config()` merges them and returns one dictionary. Pass that dictionary to `Kaizen(config=...)`.

> **Important:** `Kaizen()` on its own uses the `KaizenConfig` defaults. It does not read what you gave to `kaizen.configure()`.

### AgentManager

An `AgentManager` belongs to one `Kaizen` instance. It creates agents, keeps them by ID, and stores templates: named sets of settings that you can reuse.

### The Kaizen Class

`Kaizen` is the entry point of the framework. `Framework` is another name for the same class. Every instance already has its own manager, in `framework.agent_manager`.

## Key API

| Method / Property                                      | Parameters                      | Returns         | Description                                   |
| ------------------------------------------------------ | ------------------------------- | --------------- | --------------------------------------------- |
| `KaizenConfig()`                                       | fields, all optional            | `KaizenConfig`  | Settings of one Kaizen instance               |
| `kaizen.configure(**kwargs)`                           | `KaizenConfig` field names      | `None`          | Store global defaults                         |
| `kaizen.get_resolved_config(explicit_config)`          | `dict` (optional)               | `dict`          | Merge all stored settings                     |
| `kaizen.load_config_from_env(prefix)`                  | `prefix: str = "KAIZEN_"`       | `dict`          | Load settings from environment variables      |
| `kaizen.clear_global_config()`                         | --                              | `None`          | Forget all stored settings                    |
| `Kaizen(config)` / `Framework(config)`                 | `dict` or `KaizenConfig`        | `Kaizen`        | Framework entry point                         |
| `framework.create_agent(agent_id, config)`             | `str`, `dict`                   | agent           | Create an agent in the built-in manager       |
| `framework.agent_manager`                              | --                              | `AgentManager`  | The built-in manager                          |
| `AgentManager(kaizen_instance)`                        | a `Kaizen` instance (required)  | `AgentManager`  | A separate manager                            |
| `manager.create_agent(agent_id, config, template=...)` | `str`, `dict`, `str` (optional) | agent           | Create an agent; the ID must be unique        |
| `manager.get_agent(agent_id)`                          | `agent_id: str`                 | agent or `None` | Look up an agent                              |
| `manager.list_agents()`                                | --                              | `list[str]`     | IDs of all agents                             |
| `manager.remove_agent(agent_id)`                       | `agent_id: str`                 | `bool`          | Remove an agent; `False` if the ID is unknown |
| `manager.register_template(name, config)`              | `str`, `dict`                   | `None`          | Store a named set of settings                 |

## Code Walkthrough

### Step 1: KaizenConfig

```python
import os
from dotenv import load_dotenv
load_dotenv()

import kaizen
from kaizen import AgentManager, Framework, Kaizen, KaizenConfig

model = os.environ.get("DEFAULT_LLM_MODEL", "offline-demo")

config = KaizenConfig()
assert config.cache_enabled is True
assert config.transparency_enabled is False
```

Every field has a default, and most features start switched off. `"offline-demo"` is only a label for when no model is configured.

### Step 2: Global Defaults

```python
kaizen.configure(
    signature_programming_enabled=True,
    mcp_enabled=False,
    multi_agent_enabled=True,
    transparency_enabled=True,
)

resolved = kaizen.get_resolved_config()
assert resolved["multi_agent_enabled"] is True
assert resolved["transparency_enabled"] is True
```

Use the `KaizenConfig` field names.

### Step 3: The Framework Instance

```python
assert Kaizen is Framework  # Two names for one class

framework = Kaizen(config=resolved)
assert framework.config["transparency_enabled"] is True

plain = Kaizen()
assert plain.config["transparency_enabled"] is False  # Only the defaults
```

### Step 4: AgentManager

```python
manager = AgentManager(kaizen_instance=framework)

reviewer = manager.create_agent("reviewer", {"model": model, "temperature": 0.2})
assert manager.get_agent("reviewer") is reviewer
assert manager.list_agents() == ["reviewer"]
assert manager.get_agent("unknown") is None
```

IDs must be unique within one manager:

```python
try:
    manager.create_agent("reviewer", {"model": model})
    assert False, "A repeated agent ID should raise ValueError"
except ValueError as e:
    assert "already exists" in str(e)
```

### Step 5: Templates

```python
manager.register_template("careful", {"model": model, "temperature": 0.0})
auditor = manager.create_agent("auditor", {"max_tokens": 500}, template="careful")

assert auditor.config["temperature"] == 0.0  # From the template
assert auditor.config["max_tokens"] == 500   # From create_agent()

assert manager.remove_agent("reviewer") is True
assert manager.list_agents() == ["auditor"]
```

Settings passed to `create_agent()` win over the template.

### Step 6: The Built-In Manager

```python
framework.create_agent("helper", {"model": model})
assert framework.agent_manager.list_agents() == ["helper"]
```

Most programs use `framework.create_agent()` and never build an `AgentManager` themselves.

### Step 7: Environment Variables

```python
os.environ["KAIZEN_CACHE_TTL"] = "60"
os.environ["KAIZEN_TRANSPARENCY_ENABLED"] = "false"

env_config = kaizen.load_config_from_env(prefix="KAIZEN_")
assert env_config["cache_ttl"] == 60                 # An integer
assert env_config["transparency_enabled"] is False   # A boolean

resolved = kaizen.get_resolved_config()
assert resolved["cache_ttl"] == 60              # Only the environment sets this
assert resolved["transparency_enabled"] is True  # configure() wins
```

`load_config_from_env()` reads a fixed list of `KAIZEN_*` variables and converts each value to the right type. A value that cannot be converted raises `ValueError`.

### Step 8: Reset

```python
kaizen.clear_global_config()
assert kaizen.get_resolved_config() == {}
```

This is useful in tests.

## Common Mistakes

| Mistake                                   | Problem                                 | Fix                                                 |
| ----------------------------------------- | --------------------------------------- | --------------------------------------------------- |
| Calling `AgentManager()` with no argument | `TypeError`: it needs a Kaizen instance | Use `framework.agent_manager`, or pass the instance |
| Expecting `Kaizen()` to use `configure()` | You get only the defaults               | Pass `config=kaizen.get_resolved_config()`          |
| Misspelling a field in `configure()`      | No error, and the setting has no effect | Use the `KaizenConfig` field names                  |
| Missing `KAIZEN_` prefix in env vars      | Variables not detected                  | Use the `KAIZEN_` prefix consistently               |

## Exercises

1. **Feature Flags**: Call `kaizen.configure()` with different settings. Create a `Kaizen` instance from the resolved settings, and check them in `framework.config`.

2. **Environment Loading**: Set `KAIZEN_SIGNATURE_PROGRAMMING_ENABLED=true` in your `.env` file. Load the settings and verify that the value is a boolean.

3. **Templates**: Register two templates, `"fast"` and `"careful"`, with different temperatures. Create one agent from each, and compare their settings.

## Key Takeaways

- `KaizenConfig` lists the framework settings and their defaults.
- `kaizen.configure()` stores global defaults. `kaizen.get_resolved_config()` merges all sources.
- Pass the resolved settings to `Kaizen(config=...)` yourself.
- `AgentManager` belongs to one `Kaizen` instance. It creates agents, finds them by ID, and stores templates.
- `Kaizen` and `Framework` are two names for the same class.

## Next Chapter

[Chapter 4: LLM Providers](04_llm_providers.md) -- Configure LLM providers via environment variables and understand provider detection.
