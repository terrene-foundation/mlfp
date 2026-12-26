# Kailash SDK Textbook

83 tutorials for the Kailash Python SDK, from basic to advanced. Each tutorial is runnable code that validates the API works as documented.

**Supplementary to**: [MLFP — ML Foundations for Professionals](../README.md) at Terrene Open Academy
**Maintained by**: Terrene Foundation

## Purpose

1. **Developer reference** — learn every engine, primitive, and pattern across all 8 Kailash packages
2. **API validation** — each tutorial includes assertions that catch spec mismatches

## Structure

| Chapter        | Package                   | Tutorials |
| -------------- | ------------------------- | --------- |
| 00-core        | `kailash`                 | 10        |
| 01-dataflow    | `kailash-dataflow`        | 9         |
| 02-nexus       | `kailash-nexus`           | 9         |
| 03-kaizen      | `kailash-kaizen`          | 6         |
| 04-agents      | `kaizen-agents`           | 10        |
| 05-ml          | `kailash-ml`              | 16        |
| 06-pact        | `kailash-pact`            | 9         |
| 07-align       | `kailash-align`           | 9         |
| 08-integration | Several packages together | 5         |
| **Total**      |                           | **83**    |

## Setup

```bash
cd /path/to/mlfp
uv sync

# Run a single tutorial
uv run python textbook/python/00-core/01_workflow_builder.py

# Run all tutorials in a chapter
for f in textbook/python/00-core/*.py; do uv run python "$f"; done
```

## Tutorial Format

Every tutorial follows a consistent pattern:

1. **Header** — objective, level, what API is validated
2. **Imports** — exact imports from the SDK
3. **Demonstration** — focused example of one concept
4. **Validation** — assertions that verify the API contract
5. **Edge cases** — common mistakes and error handling
6. **PASS output** — prints `PASS: [name]` on success

## Progression

Within each chapter, tutorials progress from basic to advanced:

- **Basic** (01-03): Constructor, primary method, basic usage
- **Intermediate** (04-06): Configuration, composition, common patterns
- **Advanced** (07+): Edge cases, performance, production patterns

## License

Apache 2.0 — Terrene Foundation
