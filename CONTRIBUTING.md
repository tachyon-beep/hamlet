# Contributing to Townlet

Thanks for your interest. Townlet is a pre-release project maintained by one person, so please
open an issue to discuss anything larger than a small fix before you write the code.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Setting up

You need Python 3.14 or newer and [uv](https://github.com/astral-sh/uv). A CUDA GPU is optional.
The viewer in `frontend/` also needs Node.js, in a version its Vite release accepts; see
[frontend/README.md](frontend/README.md#prerequisites).

```bash
git clone https://github.com/tachyon-beep/hamlet
cd hamlet
uv sync --all-extras
```

Development needs both extras: `dev` (pytest, Ruff, Black, mypy) and `recording`, which mypy
needs to type-check `src/townlet/recording/`. `--all-extras` installs both.

For the viewer:

```bash
cd frontend
npm ci
npm test
```

## Running training and the viewer

See [README.md](README.md) for validating a config pack, running training and starting the live
viewer.

## The local gate

Run the same checks as the CI Lint, Tests and Config Validation jobs before you open a pull
request:

```bash
uv run ruff check .
uv run black --check src tests
uv run mypy src/townlet --show-error-codes
uv run python scripts/no_defaults_lint.py src/townlet/ --whitelist .defaults-whitelist.txt --ratchet .defaults-ratchet
uv run python scripts/validate_compiler_cli.py
uv run pytest -n auto --dist worksteal
```

`-n auto` runs the suite in parallel through pytest-xdist. The test suite also checks that the
expression function table in `docs/config-schemas/expressions.md` matches the code; if you change
an expression function, regenerate the table with
`uv run python scripts/gen_expression_functions_doc.py` (or check it with `--check`).

The full suite takes several minutes, so while iterating run the part you are changing, for
example `uv run pytest tests/test_townlet/unit/universe/`.

### Pytest markers

Defined in `pyproject.toml`:

- `gpu`: needs CUDA; these tests skip when CUDA is unavailable.
- `integration`: integration tests.
- `e2e`: end-to-end tests.
- `perf`: wall-clock ratio asserts. Deselected by default; run them with
  `uv run pytest -m perf --no-cov`.

Tests live under `tests/test_townlet/`. Test mechanics and contracts, not whether an agent learns
a particular strategy.

## Design rules

A pull request that breaks these will be asked to change.

- **Configuration over code.** If a feature can only be used by editing Python, it is not
  finished. Prefer adding declarative surface to the config schema over special-casing the
  engine.
- **Never branch on a variable's name.** Behaviour that differs per variable must come from a
  declared parameter, never from checks like `if name == "money"`.
- **No hidden defaults.** Every behavioural parameter is set explicitly in config. The config
  DTOs in `src/townlet/config/` use `extra="forbid"`, so unknown keys fail at parse time.
  `scripts/no_defaults_lint.py` enforces the rule. The few remaining whitelisted defaults are
  counted in `.defaults-ratchet`, and the check fails if the count rises **or falls**: when you
  remove a default, lower the number in `.defaults-ratchet` in the same commit.
- **No backwards compatibility before 1.0.** Breaking changes are expected. Delete old code paths
  rather than keeping fallbacks, aliases or migration shims, and let old configs fail loudly with
  a clear error.
- **Work in `src/townlet/`.** It is the only source tree.

## Where the docs live

- [docs/README.md](docs/README.md): map of the documentation and how far each part can be
  trusted.
- [docs/architecture/HLD.md](docs/architecture/HLD.md): high-level design.
- [docs/config-schemas/](docs/config-schemas/): reference for every config declaration.

Update `docs/config-schemas/` when you change a declaration schema, and update the shipped packs
under `configs/` so they still validate.

## Pull requests

- Keep each pull request small and focused on one logical change.
- Use [Conventional Commits](https://www.conventionalcommits.org/) for commit subjects and the PR
  title, for example `fix(vfs): reject writes to immutable variables`.
- Fill in the pull request template.
- CI (Lint, Tests and Config Validation) must be green before a pull request is merged.

## Reporting bugs and security issues

Use the issue templates for bugs and feature requests, and a plain issue for questions. Report
security problems privately as described in [SECURITY.md](SECURITY.md).

## License

Contributions are accepted under the [MIT License](LICENSE).
