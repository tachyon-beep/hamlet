# Scripts Directory

Utility scripts for Townlet development and CI. Run them from the repository root. Each
script's module docstring is its reference.

- [Tools](#tools) are maintained. Use them to train, score, migrate and check packs.
- [Measurement helpers](#measurement-helpers) answer one narrow question each.
- [Study records](#study-records) hold the code and results behind published findings. Do not delete them.

---

## Tools

### `run_demo.py`

**Unified demo server** for training, inference, and live visualization.

Training derives the world IDs from the selected level's `run.identity.worlds`.
Use [the compiler's inspect command](../docs/config-schemas/run.md) to view them.
The run saves the IDs beside the metrics database and checks them on resume.

```bash
# Start training + inference (then run frontend separately)
uv run python scripts/run_demo.py --config configs/default_curriculum --level L1_full_observability \
    --episodes 10000 --inference-port 8766

# In another terminal: cd frontend && npm run dev

# Resume from checkpoint
uv run python scripts/run_demo.py --config configs/default_curriculum --level L1_full_observability \
    --checkpoint-dir runs/L1_full_observability/2025-11-02_123456/checkpoints --inference-port 8766

# Custom inference port
uv run python scripts/run_demo.py --config configs/default_curriculum --level L1_full_observability \
    --episodes 5000 --inference-port 8800

# A short run on another seed, without editing the pack
uv run python scripts/run_demo.py --config configs/default_curriculum --level L1_full_observability \
    --run-seed 7 --episodes 200 --inference-port 8766
```

`--run-seed` replaces the level's `run.identity.seed` for the run. `--episodes` sets the
episode count this launch stops at. The pack is unchanged, and the run records
both settings as declared, overridden and effective. Resume with the same `--run-seed`,
and pass it to `uv run python -m townlet.demo.live_inference` for that run. `evaluate_policy.py`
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

### `evaluate_policy.py`

Scores a checkpoint or `--baseline NAME` on the pack's
[held-out worlds](../docs/config-schemas/evaluation.md#running-a-policy). `--candidate` plays the
[model that training results selected](../docs/config-schemas/candidate.md#play-the-candidate). Use
`--curiosity-source-world-ids` for per-world snapshots.

### `compare_runs.py`

Scores two policies on one declared measure in the same held-out worlds and prints one JSON report. Each side is a
checkpoint's latest learner, its candidate or a declared baseline.
See [Compare two policies](../docs/config-schemas/comparison.md).

### `learning_check/`

Trains a set of levels over several seeds, scores each checkpoint against the declared baselines and
measures the Delirium contrast. [PROTOCOL.md](learning_check/PROTOCOL.md) gives the questions, the command and the
decision rules. `train_worker.py` and `eval_worker.py` run one training or one evaluation without the viewer.

<a id="migrate-020-packs-to-the-021-integration-schema"></a>

### Migrate 0.2.0, 0.2.1 or 0.3.0 packs

Copies a 0.2.0, 0.2.1 or 0.3.0 pack, or a directory of packs, to a new directory and edits the copy for the
current loader. The output does not load in the released 0.2.1 or 0.3.0.

```bash
uv run python -m scripts.migration_0_2_1 path/to/old-pack path/to/new-pack
# Settle the fields that the command lists, then
uv run python -m townlet.universe validate path/to/new-pack
```

A pack does not compile until you settle the fields listed for it. The
[migration guide](migration_0_2_1/README.md) says
[what the tool writes and what it leaves to you](migration_0_2_1/README.md#what-the-full-conversion-writes-and-what-it-leaves-to-you),
what to check in the result and when to use `--from-schema 4`.

### `validate_compiler_cli.py`

Compiles every config pack under `configs/` through `python -m townlet.universe` and checks
that the negative fixtures still fail. CI's Config Validation job runs it.

```bash
uv run python scripts/validate_compiler_cli.py
```

To validate one pack, call the compiler CLI directly:
`uv run python -m townlet.universe validate <pack>`, which compiles and lists every level.

### `no_defaults_lint.py`

Enforces explicit configuration values in `src/townlet/`. The ratchet fails when the
whitelisted count rises or falls.

```bash
uv run python scripts/no_defaults_lint.py src/townlet/ --whitelist .defaults-whitelist.txt --ratchet .defaults-ratchet
```

See [README-no-defaults-lint.md](README-no-defaults-lint.md).

### `gen_expression_functions_doc.py`

Renders the function table in `docs/config-schemas/expressions.md` from the registry;
`--check` fails when the document has drifted.

```bash
uv run python scripts/gen_expression_functions_doc.py --check
```

---

## Measurement helpers

### `required_field_consumers.py`

Prototype report, not a gate: lists each required field of one declaration family and
says whether any execution path uses it. `required_field_consumers_runtime.py` checks
the report against the reads that execute on a real pack. Both run on the CPU.

```bash
uv run python scripts/required_field_consumers.py --family rules --format text --sites 4
```

See [README-required-field-consumers.md](README-required-field-consumers.md) for the method
and its limits.

### `benchmark_compact_token_observation.py`

CPU benchmark for token observation encoding. Every option is required. See `--help`.

### `l2_baseline.py` and `l2_token_regression.py`

Train `L2_partial_observability` and extract duration curves. The accept or reject
verdict of `l2_token_regression.py` is historical and says little about the current engine.
[Its README](../configs/benchmarks/l2_token_regression/README.md) explains why. To test whether the current engine
learns, use the [learning check](learning_check/PROTOCOL.md). To compare two policies, use `compare_runs.py`.

---

## Study records

Do not move these folders. The first two import each other, the third imports `learning_check/`, and tests, pages
and result files cite their paths.

| Folder | Supports |
| --- | --- |
| [`a44_encoder_join/`](a44_encoder_join/README.md) | [Binding a scalar to its item](../docs/experiments/a44-encoder-join.md) and [Groups and capacity](../docs/design/a44-groups-and-capacity.md) |
| [`item_identity_135/`](item_identity_135/README.md) | [Item identity selector design](../docs/design/item-identity-selector.md) |
| [`teaching_quality_213/`](teaching_quality_213/README.md) | [Scripted policies](../docs/experiments/teaching-quality-213.md), [representation](../docs/experiments/teaching-quality-213-representation.md) and [training](../docs/experiments/teaching-quality-213-training.md) |

**The recorded outputs of all three studies are kept at an earlier revision:**
[a44_encoder_join](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/a44_encoder_join/results),
[item_identity_135](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/item_identity_135/results) and
[teaching_quality_213](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results).
The five files still under `results/` stay because tests read them. Do not edit or overwrite them.
If you run a study again, write the output outside the checkout and put the findings in its page under
`docs/experiments/`. Git ignores `*.csv`, except the held-out table that a test reads.
