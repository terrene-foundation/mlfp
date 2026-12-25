# MLFP06 — End-of-Module Assessment: Language Models & Agentic Workflows

Four practical coding tasks on the module's production skills: PACT operating
envelopes and deny-paths, a governed agent's tools and config, a served
governed endpoint behind real middleware, and a governance organisation
designed from a brief. There is no multiple choice.

The tasks state **goals, contracts and acceptance criteria**. They do not
give the implementation. Designing it is part of every task.

**Duration**: 3 hours · **Total**: 100 marks · **Open book**: documentation is
allowed; AI assistants are **not** allowed.

## No LLM required

Every task runs **in-process with no LLM calls** — governance engines, tool
registries, governed-supervisor config and Nexus middleware are all exercised
directly, the way the merged exercises probe them. You do not need Ollama (or
any provider) running, and no task downloads a dataset.

## Tasks

| Task | Marks | Framework                                  | What it assesses                                                                                                                                                           | Spec lessons |
| ---- | ----- | ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ |
| 1    | 30    | PACT (`GovernanceEngine`, `RoleEnvelope`)  | Attach least-privilege envelopes; deny-paths blocked, within-envelope allowed; the installed fail-open default pinned; monotonic tightening with the real clearance ladder | 6.7          |
| 2    | 20    | Kaizen (`ToolRegistry`), kaizen-agents     | Register tools with JSON schemas and executors; build a `GovernedSupervisor` with budget + clearance set at construction                                                   | 6.5, 6.7     |
| 3    | 30    | Nexus (`NexusAuthPlugin`, JWT, rate limit) | Serve one governed endpoint: verified role claim routes the tier, body `role` is ignored, 401/429/CORS all exercised in-process                                            | 6.8, 6.7     |
| 4    | 20    | PACT (`load_org_yaml`)                     | Author a governance org from a brief (departments/teams/roles/clearances/envelopes); the grader rebuilds and probes your YAML                                              | 6.7          |

Each task directory contains:

- `problem.md`: the scenario, the interface, the acceptance criteria and the
  rules;
- `starter.py`: the contract as code (constants, signatures, a local runner).
  You complete it and submit it.

## How grading works

A grader runs your functions on data that you have not seen, and compares the
results with its own. It does not trust any number that your code reports
about itself. Hard-coded answers and unfinished starters score 0.

`problem.md` lists the acceptance criteria and explains how the marks are given.

The solutions and graders are for instructors only. They are in the private
repository `terrene-foundation/mlfp-instructor`.

## How to work

1. Read `task_N/problem.md` in full.
2. Implement the functions in `task_N/starter.py` and run it — the runner
   exercises your code end to end in-process.
3. Submit your completed `starter.py` files. Do not rename the functions or
   change their contracts.

## Rules

- No LLM calls in any task; no network listeners (Task 3 is driven
  in-process).
- No hardcoded model names — where a model name is needed (Task 2's agent),
  read the course default from `shared.mlfp06._ollama_bootstrap`.
- Governance facts as installed: `verify_action` is the only decision call;
  `.level` is one of `auto_approved` / `flagged` / `held` / `blocked`; the
  clearance ladder is `public < restricted < confidential < secret <
top_secret`; `validate_tightening` is keyword-only.
- Task 3: the handler's module must not use `from __future__ import
annotations` (Nexus's extractor reads runtime annotations); JWT HS256
  secrets must be at least 32 characters (the framework enforces it).
- Deterministic: the grader owns all randomness; the same `--seed` replays
  the same grading run.
