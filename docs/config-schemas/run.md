# Run declaration

Every level requires a wrapped `run:` declaration. Identity is the part of a
run that must not change on resume. The envelope defines how to manage outputs.

```yaml
run:
  identity: {seed: 42, worlds: 8, episodes: 100000}
  envelope:
    checkpoint_interval: 5000
    output_subdir: L1_full_observability
    recording: null
```

`seed` is nonnegative. `episodes` is positive. Write `worlds` as a positive YAML
integer. Booleans, quoted counts and floating-point numbers are refused. The declared
episode horizon controls PER beta annealing and the end-of-horizon learner
verdict. An explicit `--episodes` changes the launch stop bound only.

The compiler expands each level's `run.identity.worlds` into an ordered training
roster. The example above has eight lanes, `w0` through `w7`. Lane 10 in a
larger batch is `w10`. Per-world random streams use these IDs. The count is
the only roster input.

To see every ID, compile the pack and inspect the saved artifact.

```bash
uv run python -m townlet.universe compile configs/default_curriculum
uv run python -m townlet.universe inspect configs/default_curriculum --level L1_full_observability
```

The table shows **World Roster** for each level. Above 16 worlds it shows
the range and count. Select a level to see every ID. With `--format json`, IDs
are in `world_roster.world_ids` for the selected level or
`levels.<level>.world_roster.world_ids` for the whole pack. Training records
the same ordered roster in `<metrics-db>.run.json` and in the native checkpoint
world state. Resume checks the saved roster against the compiled run.

`checkpoint_interval` counts completed batch episodes. `output_subdir` names
the folder for a new server launch without explicit output locations.
Recording must be null or explicit. To enable it, declare the sink and the
selection rule.

```yaml
recording:
  enabled: true
  output_dir: recordings
  max_queue_size: 1000
  compression: lz4
  criteria:
    periodic: {interval: 1}
  lane: 0
```

Only periodic selection is implemented: an enabled recorder records every
episode whose id is a multiple of `interval`. `enabled` on the recorder is the
only switch; the criterion has no switch of its own. `compression` is `lz4` or
`none`. An enabled recorder requires `criteria`. A disabled recorder can
declare null criteria.

`lane` is required: the world of the batch whose episodes are recorded, as its
index in the run's world roster (`0 <= lane < identity.worlds`). One world is
recorded per run; the recording index and the files under `lane-<lane>/` carry
that lane, and video export (`--lane`) and replay read it back. The envelope
does not gate resume, so a resumed segment may declare a different lane; each
recording keeps the lane it was captured from.

`run_hash` covers only `run.identity`. Checkpoints retain that identity and use
its `episodes` for the declared-horizon verdict. The envelope is stamped and
does not gate resume. Checkpoint cadence and recording settings may change on
any resume. Recovery cuts later recordings and staging files at the verified
checkpoint frontier. It uses only the recording roots admitted in the metrics
database and the selected checkpoint's saved recording root. Other directories,
including backups, are untouched. The new binding is stored before recording
can start. Changing `output_subdir` does not move sinks in an existing run tree.

`recording.output_dir` is relative to the run's checkpoint namespace. It must be a plain relative path: absolute paths, `..` and dot-prefixed components
(reserved for checkpoint staging) are refused at compile. The
recording index stores locators relative to that namespace so replay can find
old and new recordings even when the sink moves. Use that namespace as the
recordings base directory for playback or export.

TensorBoard HParams have their own application `schema_version`
(`HPARAMS_SCHEMA_VERSION` in `src/townlet/demo/effective_telemetry.py`) and
include the resume-gated family hashes. Version 6 records the authored
`level_hash` in place of `curriculum_hash`. The effective settings record also
includes the resolved level settings and the level name. An optional family
that was not declared is stamped as `absent`.

A run records what its level's brain cannot bind, the `degraded:` lines `compile` prints: as the
database's `system_state` key `binding_degradations` (a JSON list, `[]` when nothing), as the
TensorBoard text `Training/Degraded` (only when there is a line), and in every checkpoint. The
checkpoint's copy is a record, never compared: a resume recomputes the lines from the level.
