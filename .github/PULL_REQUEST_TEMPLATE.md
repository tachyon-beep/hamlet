## Summary

What this changes, in a sentence or two. Link the issue it closes, if any.

## Why

The problem it solves or what it lets a config pack express.

## How tested

The commands you ran and anything you checked by hand.

## Checklist

- [ ] The parts of the [local gate](https://github.com/tachyon-beep/hamlet/blob/main/CONTRIBUTING.md#the-local-gate) that this change can affect pass:
  ```bash
  uv run ruff check .
  uv run black --check src tests scripts
  uv run mypy src/townlet --show-error-codes
  uv run python scripts/no_defaults_lint.py src/townlet/ --whitelist .defaults-whitelist.txt --ratchet .defaults-ratchet
  uv run python scripts/validate_compiler_cli.py
  uv run pytest -n 4 --dist worksteal
  (cd frontend && npm ci && npm test && npm run build)
  ```
- [ ] Configs still validate (shipped packs updated if a declaration schema changed)
- [ ] Docs updated if behaviour changed (including `docs/config-schemas/` for schema changes)
