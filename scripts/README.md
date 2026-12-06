# Scripts Directory

Utility scripts for Townlet development and CI. Run them from the repository root. Each
script's module docstring is its reference.

---

## Validation

### `validate_compiler_cli.py`

Compiles every config pack under `configs/` through `python -m townlet.universe` and checks
that the negative fixtures still fail. CI's Config Validation job runs it.

```bash
python scripts/validate_compiler_cli.py
```

To validate one pack, call the compiler CLI directly:
`python -m townlet.universe validate <pack>`.

### `no_defaults_lint.py`

Enforces explicit configuration values in `src/townlet/`. The ratchet fails when the
whitelisted count rises or falls.

```bash
python scripts/no_defaults_lint.py src/townlet/ --whitelist .defaults-whitelist.txt --ratchet .defaults-ratchet
```

See [README-no-defaults-lint.md](README-no-defaults-lint.md).

### `gen_expression_functions_doc.py`

Renders the function table in `docs/config-schemas/expressions.md` from the registry;
`--check` fails when the document has drifted.

### `regen_frozen_live_inputs.py`

Regenerates the pinned input digests after a shipped pack's files change. Commit the
inventory diff.

---

## Training

### `run_demo.py`

**Unified demo server** for training, inference, and live visualization.

Single-command interface for running HAMLET training with live inference server.

```bash
# Start training + inference (then run frontend separately)
python scripts/run_demo.py --config configs/default_curriculum --level L1_full_observability \
    --episodes 10000 --inference-port 8766 --world-roster /path/to/world-roster.json

# In another terminal: cd frontend && npm run dev

# Resume from checkpoint
python scripts/run_demo.py --config configs/default_curriculum --level L1_full_observability \
    --checkpoint-dir runs/L1_full_observability/2025-11-02_123456/checkpoints --inference-port 8766 --world-roster /path/to/world-roster.json

# Custom inference port
python scripts/run_demo.py --config configs/default_curriculum --level L1_full_observability \
    --episodes 5000 --inference-port 8800 --world-roster /path/to/world-roster.json
```

The metrics database selects a persistent training run. By default it is the
`metrics.db` beside the checkpoint directory. Use `--metrics-db` to select a
different database when multiple runs share a checkpoint directory. Standalone
inference takes the same database path through `--source-db`.

**Note**: Frontend runs separately for better stability and Vue HMR support.

---

## Evaluation and evidence

- `evaluate_policy.py` — evaluate one published checkpoint under a declared evaluation view.
- `benchmark_compact_token_observation.py` — CPU benchmark for token observation encoding.
- `audit_declaration_census.py` — perturb each closed-vocabulary declaration and record what
  the compiler notices.
- `check_epistemic_access.py` — behaviour comparison against an explicit parent tree.
