# Chapter 6: Presets

## Overview

Presets provide one-line middleware configuration for common deployment scenarios. Instead of manually adding each middleware, choose a preset that encodes best practices: `none`, `lightweight`, `standard`, `saas`, or `enterprise`. This chapter also covers `NexusConfig` for centralized settings, the `NexusEngine` builder pattern for production deployments, and the `Preset` enum for cross-SDK parity with the Rust implementation.

## Prerequisites

- Completed Chapter 5: Middleware
- Understanding of middleware stacks and their purpose
- Familiarity with the builder pattern

## Concepts

### What Are Presets?

A preset is a named collection of middleware and plugin factories. Each factory receives a `NexusConfig` and returns a middleware or plugin tuple. Presets are progressive -- each level lists everything from the previous level plus more:

| Preset        | Middleware Factories | Plugin Factories | Lists                         |
| ------------- | -------------------- | ---------------- | ----------------------------- |
| `none`        | 0                    | 0                | Nothing                       |
| `lightweight` | 2                    | 0                | CORS + Security Headers       |
| `standard`    | 5                    | 0                | + CSRF + Rate Limit + Metrics |
| `saas`        | 5                    | 4                | + JWT + RBAC + Tenant + Audit |
| `enterprise`  | 5                    | 6                | + SSO + Feature Flags         |

A factory can also return nothing. The metrics middleware, for example, is added only when `metrics_enabled=True`.

> **Security warning:** in this version the plugin factories are placeholders. They log "not yet implemented" and install nothing. The `saas` and `enterprise` presets do **not** check logins, even when you set `jwt_secret`. Step 4 shows how to add the login check with `NexusAuthPlugin`.

### NexusConfig

`NexusConfig` centralizes all settings that preset factories need: CORS origins, JWT secrets, rate limits, audit settings, and more. Secrets are redacted in `__repr__()` for safety.

### NexusEngine

`NexusEngine` wraps `Nexus` with enterprise middleware and a fluent builder API. It matches `kailash-rs NexusEngine` for cross-SDK parity and is the recommended entry point for production deployments.

## Key API

| Method / Property                 | Parameters                                                            | Returns                   | Description                                           |
| --------------------------------- | --------------------------------------------------------------------- | ------------------------- | ----------------------------------------------------- |
| `PRESETS`                         | --                                                                    | `dict[str, PresetConfig]` | All named presets                                     |
| `get_preset(name)`                | `name: str`                                                           | `PresetConfig`            | Get preset by name (raises `ValueError` for unknowns) |
| `PresetConfig`                    | `.name`, `.description`, `.middleware_factories`, `.plugin_factories` | dataclass                 | Preset definition                                     |
| `NexusConfig()`                   | `cors_origins`, `jwt_secret`, `rate_limit`, `environment`, etc.       | config object             | Centralized settings                                  |
| `apply_preset(app, name, config)` | `app: Nexus`, `name: str`, `config: NexusConfig`                      | `None`                    | Apply preset manually                                 |
| `NexusAuthPlugin.basic_auth(jwt)` | `jwt: JWTConfig`                                                      | `NexusAuthPlugin`         | Login check with JWT tokens                           |
| `app.add_plugin(plugin)`          | `plugin`                                                              | `Nexus`                   | Install a plugin                                      |
| `app.plugins`                     | --                                                                    | `dict`                    | Installed plugins by name                             |
| `NexusEngine.builder()`           | --                                                                    | `NexusEngineBuilder`      | Start building a NexusEngine                          |
| `.preset(p)`                      | `p: Preset`                                                           | builder                   | Set preset on builder                                 |
| `.bind(addr)`                     | `addr: str`                                                           | builder                   | Set the port. A firewall must limit who can connect   |
| `.config(**kwargs)`               | keyword args                                                          | builder                   | Set Nexus config                                      |
| `.build()`                        | --                                                                    | `NexusEngine`             | Build the engine                                      |
| `.enterprise(config)`             | `EnterpriseMiddlewareConfig`                                          | builder                   | Set enterprise config                                 |
| `Preset` enum                     | `NONE`, `SAAS`, `ENTERPRISE`                                          | enum                      | Cross-SDK preset enum                                 |

## Code Walkthrough

### Step 1: Explore the Preset Registry

```python
from nexus.presets import PRESETS, get_preset

assert "none" in PRESETS
assert "lightweight" in PRESETS
assert "standard" in PRESETS
assert "saas" in PRESETS
assert "enterprise" in PRESETS

lightweight = get_preset("lightweight")
assert lightweight.name == "lightweight"
assert len(lightweight.middleware_factories) == 2
```

### Step 2: NexusConfig

```python
from nexus.presets import NexusConfig

config = NexusConfig(
    cors_origins=["https://app.example.com"],
    jwt_secret="super-secret-key",
    rate_limit=200,
    environment="production",
)

# Secrets are redacted in repr
repr_str = repr(config)
assert "[REDACTED]" in repr_str
assert "super-secret-key" not in repr_str
```

### Step 3: Using Presets with Nexus Constructor

```python
from nexus import Nexus

app = Nexus(
    preset="lightweight",
    cors_origins=["https://app.example.com"],
    enable_durability=False,
)

assert app._active_preset == "lightweight"
```

This is the simplest way to apply a preset -- pass `preset=` to the constructor.

### Step 4: Add the Login Check

```python
import secrets

from nexus.auth import JWTConfig, NexusAuthPlugin
from nexus.presets import apply_preset

saas_app = Nexus(api_port=8002, enable_durability=False)
apply_preset(saas_app, "saas", NexusConfig(jwt_secret=secrets.token_urlsafe(32)))

assert saas_app.plugins == {}  # The preset installed no login check

saas_app.add_plugin(
    NexusAuthPlugin.basic_auth(jwt=JWTConfig(secret=secrets.token_urlsafe(32)))
)

assert "nexus_auth" in saas_app.plugins
stack = [m.cls.__name__ for m in saas_app.fastapi_app.user_middleware]
assert "JWTMiddleware" in stack
```

In a real app, read the secret from `.env`.

A request without a valid token now gets a 401 answer, except on a short list of open routes. By default these are `/health`, `/metrics`, `/docs`, `/openapi.json`, `/redoc`, `/auth/login`, `/auth/refresh` and `/auth/sso/*`. So everyone can read your metrics and your API description. To choose your own list, use `JWTConfig(secret=..., exempt_paths=["/health"])`.

Send two kinds of request without a token, to see both cases:

```python
import asyncio

import httpx


def send(app: Nexus, method: str, path: str) -> httpx.Response:
    """Send one request, without a token, inside this process."""

    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app.fastapi_app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://localhost"
        ) as client:
            return await client.request(method, path)

    return asyncio.run(run())


assert send(saas_app, "GET", "/workflows").status_code == 401  # Protected
assert send(saas_app, "GET", "/health").status_code == 200  # Open to everyone
assert send(saas_app, "GET", "/metrics").status_code == 200  # Open to everyone
```

> **Security warning:** `NexusAuthPlugin` protects HTTP only. Nexus also starts a built-in MCP server on `mcp_port` (default 3001), open on every network interface. It answers without a login check, and `enable_auth=True` does not change that. Block that port with a firewall, or do not publish it from your container.

### Step 5: NexusEngine Builder

```python
from nexus import NexusEngine, Preset

engine = (
    NexusEngine.builder()
    .preset(Preset.SAAS)
    .bind("0.0.0.0:8080")
    .config(enable_durability=False)
    .build()
)

assert isinstance(engine.nexus, Nexus)
assert engine.bind_addr == "0.0.0.0:8080"
```

The builder pattern provides fluent configuration for production deployments.

> **Security warning:** the engine uses only the **port** of `bind()`. In this version the server listens on every network interface (`0.0.0.0`), even if you ask for `127.0.0.1`. Use a firewall to keep the port private.

### Step 6: EnterpriseMiddlewareConfig

```python
from nexus.engine import EnterpriseMiddlewareConfig

enterprise_config = EnterpriseMiddlewareConfig(
    enable_csrf=True,
    enable_audit=True,
    enable_metrics=True,
    enable_rate_limiting=True,
    rate_limit_rpm=500,
    enable_cors=True,
    cors_origins=["https://api.example.com"],
)

engine2 = (
    NexusEngine.builder()
    .enterprise(enterprise_config)
    .bind("0.0.0.0:9090")
    .config(enable_durability=False)
    .build()
)

# This is only the stored value
assert engine2.enterprise_config.rate_limit_rpm == 500
```

The engine passes the CORS origins and the metrics switch on to Nexus. The other switches, such as `enable_audit`, are stored but do not add middleware.

`rate_limit_rpm` is stored too, but the server does not use it. The server tells each caller the real limit in a response header, and it is still 100, the default. `Nexus(preset=..., rate_limit=500)` has the same problem. To change the limit, build without a preset and then call `apply_preset()` with your own `NexusConfig`:

```python
def enforced_limit(app: Nexus) -> str:
    """Read the limit header of one answer."""
    return send(app, "GET", "/health").headers["X-RateLimit-Limit"]


assert enforced_limit(engine2.nexus) == "100"  # Not 500

engine3 = (
    NexusEngine.builder()
    .bind("0.0.0.0:9090")
    .config(enable_durability=False)
    .build()
)
apply_preset(
    engine3.nexus,
    "standard",
    NexusConfig(cors_origins=["https://api.example.com"], rate_limit=500),
)

assert enforced_limit(engine3.nexus) == "500"
```

### Step 7: Register Workflows on NexusEngine

```python
from kailash import WorkflowBuilder

wb = WorkflowBuilder()
wb.add_node("PythonCodeNode", "double", {
    "code": "output = n * 2",
    "inputs": {"n": "int"},
    "output_type": "int",
})

engine.register("double", wb.build(name="double"))
assert "double" in engine.nexus._workflows
```

`NexusEngine.register()` delegates to the underlying Nexus instance.

## Common Mistakes

| Mistake                                                  | Problem                         | Fix                                    |
| -------------------------------------------------------- | ------------------------------- | -------------------------------------- |
| Expecting the `saas` preset to check logins              | Anyone can call your workflows  | Install `NexusAuthPlugin`              |
| Expecting the login check on every route                 | `/metrics` and `/docs` are open | Set `exempt_paths` in `JWTConfig`      |
| Misspelling preset name                                  | `ValueError: Unknown preset`    | Check `PRESETS.keys()` for valid names |
| Overriding preset with `add_middleware()` after applying | Duplicate middleware            | Choose one approach: preset OR manual  |
| Logging NexusConfig with secrets                         | Security leak                   | Use `repr()` which redacts secrets     |

## Exercises

1. **Preset Inventory**: Iterate over all presets and print their name, middleware count, and plugin count. Create a table showing the progressive growth from `none` to `enterprise`.

2. **NexusConfig Defaults**: Create a `NexusConfig()` with no arguments. Print all default values. Which settings are development-friendly? Which are security-conscious?

3. **Engine Builder**: Build a `NexusEngine` with the `ENTERPRISE` preset, the port 443, and `rate_limit_rpm=1000`. Use `enforced_limit()` from Step 6 to find the limit the server really uses. Then change your code so that it is 1000.

## Key Takeaways

- Five named presets provide progressive middleware stacks: none, lightweight, standard, saas, enterprise.
- `get_preset(name)` retrieves a preset; `ValueError` for unknown names.
- `NexusConfig` centralizes all settings with secret redaction in `repr()`.
- `Nexus(preset="lightweight")` is the simplest one-line middleware setup.
- `NexusEngine.builder()` provides a fluent builder for production deployments.
- The `Preset` enum (`NONE`, `SAAS`, `ENTERPRISE`) maintains cross-SDK parity.
- `EnterpriseMiddlewareConfig` sets the CORS origins and metrics for the engine.
- To set the rate limit, call `apply_preset()` with `NexusConfig(rate_limit=...)`.
- No preset checks logins. Install `NexusAuthPlugin` for HTTP, check its open routes, and block the MCP port.

## Next Chapter

[Chapter 7: Event Bus](07_event_bus.md) -- Deep dive into the EventBus for event-driven patterns, including publishing, subscribing, filtering, and history management.
