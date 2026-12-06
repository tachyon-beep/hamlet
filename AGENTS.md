# Repository Guidelines

## CRITICAL: Pre-Release Status - ZERO Backwards Compatibility Required

**THIS PROJECT IS PRE-RELEASE WITH ZERO USERS AND ZERO DOWNLOADS.**

**Owner clarification — no legacy compatibility:** We do not need legacy behavior
or backwards compatibility. Replace obsolete APIs, state formats, and runtime
protocols directly, and update their callers, tests, and documentation together.
Do not retain `legacy_*` modes, compatibility adapters, deprecated aliases, or
fallback paths solely to preserve old behavior. This instruction supersedes
earlier BAC remediation guidance that required retaining such compatibility.

**ABSOLUTE RULES:**

1. **NO backwards compatibility arrangements** - Delete old code paths immediately
2. **NO fallback mechanisms** - Breaking changes are free and encouraged
3. **NO deprecation warnings** - Just break things and update references
4. **NO migration paths** - Old configs/code should fail loudly, not be supported
5. **NO "support both old and new"** - Technical debt for a non-existent user base is inexcusable

## Project Structure & Module Organization

Core reinforcement-learning code lives in `src/townlet/` (`environment/`, `agent/`, `training/`). Config presets are under `configs/`, and runnable entry points (for example `scripts/run_demo.py`) sit in `scripts/`. Tests mirror the runtime layout: units in `tests/test_townlet/unit/`, integration and e2e flows beside them. The Vue observer UI is isolated in `frontend/`, and experiment artifacts belong in `runs/` but out of version control.

## Build, Test, and Development Commands

- Run Python from the shared environment: `PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 /home/john/hamlet/.venv/bin/python`.
- Tests: `... -m pytest --no-cov -p no:cacheprovider -q -n 2 <paths>`; run the affected suites, not the whole tree, unless asked.
- Give every pytest run its own temp dir on disk: `--basetemp=$PWD/.pt-basetemp/<unique> -o tmp_path_retention_policy=none`, which git ignores; delete it afterwards. `/tmp` is RAM-backed on this machine, and pytest's shared `/tmp/pytest-of-$USER` keeps only the last three directories, so concurrent sessions delete each other's test files mid-run. Never run two pytest processes in the same worktree at once (they race on the compile cache).
- Statics: `/home/john/hamlet/.venv/bin/ruff check .`, `black --check src tests scripts`, `mypy src/townlet`, and `python scripts/no_defaults_lint.py src/townlet/ --whitelist .defaults-whitelist.txt --ratchet .defaults-ratchet` (the ratchet fails if the count rises or falls; set it to the new count in the same commit).
- `npm install && npm run dev` from `frontend/` — serve the visualization dashboard when validating inference pipelines.

## Coding Style & Naming Conventions

Python code follows Black formatting with a 140-character line limit and 4-space indentation. Keep imports sorted (Ruff enforces this), prefer type-hinted functions, and avoid hidden defaults so the no-defaults guard stays green. Use `snake_case` for functions and modules, `PascalCase` for classes, and suffix async utilities with `_async`. Frontend code should keep the existing Vue single-file component structure and ESLint defaults.

## Testing Guidelines

Pytest auto-discovers files named `test_*.py`, classes `Test*`, and functions `test_*`. Maintain ≥70% coverage by extending `tests/test_townlet/` alongside each feature, and place heavyweight scenarios under `slow` or `gpu` markers so they stay opt-in locally. When reproducing bugs, add regression cases under `tests/test_townlet/regressions/` with fixtures in `fixtures/`. Use integration flows when the curriculum hand-off is involved.

## Commit & Pull Request Guidelines

Commit history uses Conventional Commit semantics (`feat(env): ...`, `fix(actions): ...`); continue that pattern with imperative subject lines under 72 characters. Every PR should outline functional impact, list test commands (`uv run pytest`, etc.), and link related issues. Provide screenshots when the UI changes, note migrations in `configs/`, and document behavioral shifts in `docs/` or the changelog as needed.

## Security & Configuration Tips

Load secrets via environment variables or `.env` files; never commit credentialized configs or generated databases (`test.db`) and large artifacts in `runs/`. Reuse the provided YAML configs instead of hard-coding paths, and validate new endpoints against `SECURITY.md` guidelines before exposing them in the API layer.

## Working method

No evidence files, receipts, custody records, handoff notes or process documents: deliver code, tests and a commit. Do not write under `/mnt`. Do not run `uv sync`; do not create per-worktree virtual environments. Scratch files go under your worktree's `.pt-basetemp/` (on disk; `/tmp` is RAM-backed); keep them small and delete them when done.
