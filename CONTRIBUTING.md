# Contributing to Townlet

Thanks for your interest. Townlet is a pre-release project maintained by one person, so please
open an issue to discuss anything larger than a small fix before you write the code.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Setting up

You need Linux to train, evaluate, serve or run the tests. `python -m townlet.universe` checks a pack
without it.

You need Python 3.14 or newer and [uv](https://github.com/astral-sh/uv). A CUDA GPU is optional.
The viewer in `frontend/` also needs Node.js, in a version its Vite release accepts; see
[frontend/README.md](frontend/README.md#prerequisites).

```bash
git clone https://github.com/tachyon-beep/hamlet
cd hamlet
uv sync --all-extras --locked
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

CI runs the Lint, Tests, Config Validation and Frontend jobs on every pull request. Before you open
one, run the checks that your change can affect:

| Change | Run |
| --- | --- |
| Documentation only | Nothing, unless you edited `docs/config-schemas/` or `docs/architecture/VFS.md`. Then run the tests that read them, listed below. |
| One area of the code | The linters and the tests for that area |
| Shared behaviour, a persisted format, or a change ready to merge | Everything below, once, on the final tree |

```bash
uv run ruff check .
uv run black --check src tests scripts
uv run mypy src/townlet --show-error-codes
uv run python scripts/no_defaults_lint.py src/townlet/ --whitelist .defaults-whitelist.txt --ratchet .defaults-ratchet
uv run python scripts/validate_compiler_cli.py
uv run pytest -n 4 --dist worksteal
(cd frontend && npm ci && npm test && npm run build)
```

`-n 4` runs the suite in four processes through pytest-xdist. Each process loads PyTorch, so choose
the number by free memory as well as by CPUs, and run one suite at a time on a shared machine.
`-n auto` starts about one process per CPU. CI uses it because its runners do nothing else.

These tests read examples and tables from the documentation:

```bash
uv run pytest --no-cov tests/test_townlet/unit/config/test_vfs_doc_transition_rule_examples.py \
  tests/test_townlet/unit/environment/test_interaction_expression_functions.py \
  tests/test_townlet/unit/universe/test_compiled_reference_edge_cases.py \
  tests/test_townlet/unit/world/expression/test_expression_functions_doc.py
```

The test suite also checks that the
expression function table in `docs/config-schemas/expressions.md` matches the code; if you change
an expression function, regenerate the table with
`uv run python scripts/gen_expression_functions_doc.py` (or check it with `--check`).

The full suite takes about an hour in CI. While iterating, run the part you are changing, for
example `uv run pytest tests/test_townlet/unit/universe/`.

### CUDA

CI has no GPU. To run the suite as CI does on a machine that has one, hide the GPU:

```bash
CUDA_VISIBLE_DEVICES= uv run pytest tests -q --no-cov -p no:cacheprovider -n 4 --dist worksteal
```

If your change touches device placement, curiosity, replay, checkpoints or resume, also run the
CUDA paths on a CUDA machine. This covers every CUDA-gated test, the exploration suites and real
training on CUDA:

```bash
uv run pytest -q --no-cov -p no:cacheprovider -n 2 tests/test_townlet/integration/test_cuda_training.py \
  tests/test_townlet/unit/exploration $(grep -rl "cuda.is_available" tests --include='test_*.py') \
  tests/test_townlet/regressions/bac/test_{backend_factory,checkpoint_consumer,clock_stamp,item_rng,local_service,population_scope,private_*,rng_*,scope_*,world_snapshot_inventory}.py
```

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
- **No hidden defaults.** A pack states every behavioural setting. Where a field may be left out,
  its reference page says when and what that means. The config DTOs in `src/townlet/config/` use
  `extra="forbid"`, so unknown keys fail at parse time. `scripts/no_defaults_lint.py` finds
  defaults in the code. Those that remain are whitelisted and counted in `.defaults-ratchet`, and
  the check fails if the count rises **or falls**: when you remove a default, lower the number in
  the same commit. Use an exception only for a specific field or function and explain its purpose
  in the whitelist.
- **No backwards compatibility before 1.0.** Breaking changes are expected. Delete old code paths
  rather than keeping fallbacks, aliases or migration shims, and let old configs fail loudly with
  a clear error.
- **Work in `src/townlet/`.** It is the only source tree.
- **No domain knowledge in the engine.** The engine and compiler turn any well-formed pack into a
  correct, reproducible, trainable problem; the pack says what the world is. A mechanic such as a
  per-tick drain is a rule the pack declares, never engine code, and the needs of a shipped pack
  never justify engine schema. The compiler refuses only what mechanically cannot work;
  `python -m townlet.universe check` reports what merely looks wrong.
- **Worlds are independent.** A training batch is N independent single-agent worlds. Global
  variables, items, effects, affordance layout and state, and random streams are all per world.
  The test is a world-0 differential: hold the other worlds' actions and any shared inputs fixed,
  change only world 0's actions, and worlds 1 to N-1 must stay bitwise identical. Learning is
  shared on purpose. One learner trains on every world, so experience from world 0 can change
  later choices elsewhere.
- **One spelling per reference.** In an expression, `x` is a registry variable, read in this world
  by its declared scope, and `item.x` is the state of the bound item. Old storage roots (`bar.`,
  `env.`, `temporal.`, `vfs.`) are refused at compile with the spelling to use, and so is every
  other form. See [variables](docs/config-schemas/variables.md#one-spelling-per-reference).
- **Correctness outranks parity.** Fix an engine defect even when the fix changes results. A
  pinned value or regression trace detects a change; it never protects a defect. Interesting
  failures that agents learn, such as reward hacking, are kept as teaching material; wrong engine
  arithmetic is not.

## Persisted formats and hashes

- **A change to a persisted shape moves its version constant in the same commit**, for example
  `COMPILED_SCHEMA_VERSION` (`universe/compiled.py`), `CHECKPOINT_FORMAT_VERSION`
  (`training/checkpoint_utils.py`), `RECORDING_FORMAT_VERSION` (`recording/data_structures.py`),
  `DEMO_SCHEMA_VERSION` (`demo/database.py`) or a replay buffer's format version. Tests refer to
  versions through the constant, never a literal. Old versions are refused on load, not migrated.
- **Content hashes may move.** When a change moves a family hash or a layout hash, name the moved
  hashes in the commit message. Do not add a compatibility path for old artifacts or checkpoints.
- **`token_type_schema_hash` must match for a transfer.** It is not sufficient: transfer also
  checks the brain, actions and reward. Every compilable shipped level shares one value, and the
  tests check that they agree. Moving it is a design change: the commit
  message records the old and new values and the reason, and updates the recorded value in
  `tests/test_townlet/unit/universe/test_step4_token_parity.py` and the payload pinned by
  `test_meters_payload_approved.py`.

## Where the docs live

- [docs/README.md](docs/README.md): map of the documentation and how far each part can be
  trusted.
- [docs/architecture/HLD.md](docs/architecture/HLD.md): high-level design.
- [docs/architecture/DECISIONS.md](docs/architecture/DECISIONS.md): the design decisions, by number
  (q1 to q66) or by date and heading. Where merged code and a decision disagree, the decision
  stands until it is changed.
- [docs/design/](docs/design/) and [docs/roadmap.md](docs/roadmap.md): the design by subject, and planned work.
- [docs/config-schemas/](docs/config-schemas/): reference for every config declaration.

Update `docs/config-schemas/` when you change a declaration schema, and update the shipped packs
under `configs/` so they still validate.

## Pull requests

- Keep each pull request small and focused on one logical change.
- Use [Conventional Commits](https://www.conventionalcommits.org/) for commit subjects and the PR
  title, for example `fix(vfs): reject writes to immutable variables`.
- Fill in the pull request template.
- CI (Lint, Tests, Config Validation and Frontend) must be green at the pull request's latest
  commit before it is merged. These jobs run on every pull request and on pushes to `main` and
  `release-*`; a push to any other branch gets no CI until a pull request is open. The Full Test
  Suite runs nightly against the default branch.

## Making a release

The version number, the tag and the GitHub release each need the project owner's approval.

1. In one commit, set the version in all of these: `pyproject.toml`; `uv.lock` (run `uv lock`);
   `frontend/package.json` and `frontend/package-lock.json` (run
   `npm version <version> --no-git-tag-version` in `frontend/`); and `version` and
   `date-released` in `CITATION.cff`. In `CHANGELOG.md`, move the unreleased entries under the
   new version and give the current format version numbers. Check the lock with
   `uv lock --check`.
2. Run [the local gate](#the-local-gate), including the [CUDA](#cuda) commands.
3. From a fresh clone, run the [README](README.md) quick start on CPU and on CUDA.
4. Open a pull request, wait for CI to pass at its latest commit, and merge it.
5. Wait for CI to pass on the merge commit on `main`.
6. Put an annotated tag `v<version>` on that merge commit and publish a GitHub release for it,
   marked as a pre-release.
7. Write the release notes from the changelog, with links pinned to the tag.

## Reporting bugs and security issues

Use the issue templates for bugs and feature requests, and a plain issue for questions. Report
security problems privately as described in [SECURITY.md](SECURITY.md).

## License

Contributions are accepted under the [MIT License](LICENSE).
