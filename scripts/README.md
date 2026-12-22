# Scripts Directory

Utility scripts for Townlet development and CI. Run them from the repository root. Each
script's module docstring is its reference.

---

## Validation

### Migrate 0.2.0 packs to the 0.2.1 integration schema

Start from the [quick start](../README.md#quick-start). The [migration guide](migration_0_2_1/README.md)
covers both a full 0.2.0 conversion and the shorter schema 4 route.
Run the command from the repository root. Give it one pack root or a directory
containing packs. Choose a new destination outside the source tree. Its parent
directory must exist.

```bash
uv run python -m scripts.migration_0_2_1 ../original/configs ./converted
# Settle the fields that the command lists, then
uv run python -m townlet.universe validate ./converted/default_curriculum
uv run python -m townlet.universe compile ./converted/default_curriculum
```

The tool copies the inputs, checks YAML syntax and duplicate keys, and publishes
the destination only after all migration steps succeed. Read-only input is safe.
Copied directories and YAML files are writable by their owner. The tool skips
`.compiled` and `.git`. Materialize symlinks, expand null aliases in
`enabled_actions` and expand aliases shared across declarations that must move
to separate files. Keep the original files until you have validated each
converted pack.

The converted pack does not compile yet. The command ends by listing, by file,
line and field, what you still have to settle. This includes the reward's name,
any retired terminal `outcome` and the execution limits. The
[guide](migration_0_2_1/README.md#what-the-full-conversion-writes-and-what-it-leaves-to-you)
explains each one, and shows the new fields that the tool fills in because only
one value does what 0.2.0 did. The migration preserves intentional negative
fixtures, so a pack that was meant to fail still does.

The current steps materialize inherited level settings in each `level.yaml`,
replace null action lists with `{custom: []}`, declare the former Q-head settings
and set each grid's structure limit to its existing connected region count.
Review that limit if you plan to add walls.

For actions and items, the tool spells out empty lists and nullable fields.
A stored variable gains `expression: null`. A rule or write gets `priority: null`
where it used declaration order. For rules and action writes, the tool emits
the integer the old parser assigned to a quoted number, integral float or
boolean priority. Check these choices before training. A priority, including
one derived from a rule, must fit a nonnegative signed 64-bit integer.
A null write phase inherits the rule phase.
A null write label uses the rule and variable IDs. The migration preserves a
custom `telemetry_label` or, for a legacy `effect`, writes the old diagnostic
label. It drops item `tags` and converts the former `clamp` and `last_write_wins`
compositions to `overwrite`, preserving any independent `clamp` bounds.
Give each custom item command at least one effect. Expand shared YAML aliases
if a change would alter an unrelated field. Remove any non-null `when_ast`
and supply the predicate as `when` before migration. An empty `when_ast`
is discarded.

The migration reconciles the old profile spellings before producing
[groups](../docs/config-schemas/groups.md). If both old and new names occur
on one row, choose one before migration. Read the generated `items.actions`
and per-type programs. A shared pickup keeps a ground object's physical
position. The migration guide covers changes to selection and spawn origins.
The tool drops `semantic_type` where `exposed_to: []`. It preserves the
labels used by exposed variables and clocks.

The tool removes `recording.enabled: true` and replaces a disabled recording
block with `recording: null`. Each run envelope needs either that explicit
null or a [recording block](../docs/config-schemas/run.md#checkpoints-and-recordings).
Start a new run in an empty directory. The tool migrates declarations only.
Renaming a checkpoint cannot convert its saved state.

For each effective drive and learner pair the migrator moves `intrinsic` to
the learner and sets `reward_transform: {type: none}`. It creates a local
learner when inherited settings differ. With `adaptive_rnd` it adds an
`episode_length` measure, selects it in `level.progress_measure`, moves
`survival_window` to `measure_window` and writes `target` as the old fraction
times the level's time limit, rounded down. The target remains fixed if you
edit the time limit later. Other levels get `progress_measure: null`.
Use [a goal or variable measure](../docs/config-schemas/measures.md#measure-progress)
if a longer episode would be a poor sign of progress. Review the new target
and variance threshold in the chosen measure's units.

The L2 benchmark's standalone learner template takes its new fields from
the converted default curriculum's L2 learner. When all levels replace an
unused pack learner and supply different local policies with no pack drive,
remove that unused learner first. The converter refuses the ambiguity.
Expand aliases on moved keys before converting. The tool checks that removal
of `intrinsic` preserves every extrinsic and shaping term.

The expression pass converts `sum_agents`, `min_agents`, `max_agents`,
`mean_agents`, `any_agents` and `all_agents` to `*_over` calls. It selects the
world's one agent with `where: true` and writes a typed fallback in the
unreachable `empty:` branch (numeric zero, `false` for any, `true` for all).
Choose the empty value deliberately when you add a filter. For example, a
count of live agents can use `"sum_over(where(alive, 1, 0), where: true, empty: 0)"`.
The old `simplex_noise` alias becomes `perlin_noise`.

The tool removes the fourth argument of `time_in_window` only when its literal
period agrees with the `day_length` of every level using that declaration.
Resolve a different or computed period before migrating. If a pack declaration
needs different expressions per level, override the family on those levels.
The compiler requires an active clock for every window, including
`stratum.temporal_support: enabled` and `level.active_temporal: true`.

Remove `--world-roster` from scripts that launch training. The [run](../docs/config-schemas/run.md)
supplies the ordered IDs from its world count. Write `run.identity.worlds` as a
positive YAML integer. Existing files with custom IDs cannot choose the new
training streams.

Migration adds [held-out worlds](../docs/config-schemas/evaluation.md) `eval0`
and `eval1` at pack scope. Size this list for your experiment before comparing
runs. Each evaluation protocol gains `random` for uniform legal decisions and
`wait` where all levels using that protocol enable WAIT. Existing explicit
rosters and baseline declarations are preserved. For per-world curiosity
snapshots, select one training source ID per held-out world when evaluating.

A second pass keeps explicit choices. Recompile packs and start fresh checkpoints.
The tool converts configuration files only. It cannot convert a checkpoint or a compiled artifact.

### `validate_compiler_cli.py`

Compiles every config pack under `configs/` through `python -m townlet.universe` and checks
that the negative fixtures still fail. CI's Config Validation job runs it.

```bash
python scripts/validate_compiler_cli.py
```

To validate one pack, call the compiler CLI directly:
`python -m townlet.universe validate <pack>`, which compiles and lists every level.

### `no_defaults_lint.py`

Enforces explicit configuration values in `src/townlet/`. The ratchet fails when the
whitelisted count rises or falls.

```bash
python scripts/no_defaults_lint.py src/townlet/ --whitelist .defaults-whitelist.txt --ratchet .defaults-ratchet
```

See [README-no-defaults-lint.md](README-no-defaults-lint.md).

### `required_field_consumers.py`

Prototype report, not a gate: lists each required field of one declaration family and
says whether any execution path uses it. `required_field_consumers_runtime.py` checks
the report against the reads that execute on a real pack. Both run on the CPU.

```bash
uv run python scripts/required_field_consumers.py --family rules --format text --sites 4
```

See [README-required-field-consumers.md](README-required-field-consumers.md) for the method
and its limits.

### `gen_expression_functions_doc.py`

Renders the function table in `docs/config-schemas/expressions.md` from the registry;
`--check` fails when the document has drifted.

---

## Training

### `run_demo.py`

**Unified demo server** for training, inference, and live visualization.

Training derives the world IDs from the selected level's `run.identity.worlds`.
Use [the compiler's inspect command](../docs/config-schemas/run.md) to view them.
The run saves the IDs beside the metrics database and checks them on resume.

```bash
# Start training + inference (then run frontend separately)
python scripts/run_demo.py --config configs/default_curriculum --level L1_full_observability \
    --episodes 10000 --inference-port 8766

# In another terminal: cd frontend && npm run dev

# Resume from checkpoint
python scripts/run_demo.py --config configs/default_curriculum --level L1_full_observability \
    --checkpoint-dir runs/L1_full_observability/2025-11-02_123456/checkpoints --inference-port 8766

# Custom inference port
python scripts/run_demo.py --config configs/default_curriculum --level L1_full_observability \
    --episodes 5000 --inference-port 8800

# A short run on another seed, without editing the pack
python scripts/run_demo.py --config configs/default_curriculum --level L1_full_observability \
    --run-seed 7 --episodes 200 --inference-port 8766
```

`--run-seed` replaces the level's `run.identity.seed` for the run. `--episodes` sets the
episode count this launch stops at. The pack is unchanged, and the run records
both settings as declared, overridden and effective. Resume with the same `--run-seed`,
and pass it to `python -m townlet.demo.live_inference` for that run. `evaluate_policy.py`
and policy transfer read the run seed from the checkpoint.
Raise `--episodes` to extend the run. See [launch overrides](../docs/config-schemas/run.md#launch-overrides).

The metrics database selects a persistent training run. By default it is the
`metrics.db` beside the checkpoint directory. Use `--metrics-db` to select a
different database when multiple runs share a checkpoint directory. Standalone
inference takes the same database path through `--source-db`.

For [policy transfer](../README.md#transfer-a-policy), use `--transfer-checkpoint`,
`--source-db`, `--source-config`, `--source-level`, `--parameter-policy` and
`--state-policy` together. The receiver starts a new run. Its `training.log`
includes the transfer report.

**Note**: Frontend runs separately for better stability and Vue HMR support.

---

## Evaluation and benchmarks

- `evaluate_policy.py` — score a checkpoint or `--baseline NAME` on the pack's
  [held-out worlds](../docs/config-schemas/evaluation.md). Use
  `--curiosity-source-world-ids` for per-world snapshots.
- `benchmark_compact_token_observation.py` — CPU benchmark for token observation encoding.

### Item identity experiments (issue #135)

[`item_identity_135/`](item_identity_135/README.md) holds an observation probe and a supervised
experiment on whether a brain can tell two item types apart and bind type to position.
Its README gives the commands, CPU runtimes and recorded CPU-only results.
