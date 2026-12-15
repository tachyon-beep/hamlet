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

## Checkpoints and recordings

`checkpoint_interval` counts completed batch episodes. `output_subdir` names
the folder for a new server launch without explicit output locations.

In `checkpoint_save00001_next00014.pt`, save 1 follows 14 completed batch
episodes. Resume starts at episode 14. Episodes are numbered from zero, so
the last completed episode was 13. An initial save has `next00000`.
Several saves can capture the same boundary. For `--rewind-to-sequence`,
use the save number. Keep the matching `.pt.sha256` digest with each file.
The loader checks both numbers against the saved state. If a save stops
after writing the digest, resume removes that incomplete save before
reusing its number. A direct retry must use the same episode boundary
while the digest remains.

Every envelope must declare `recording`. Use `recording: null` to turn
recording off. A recording block turns it on and requires a selection rule.

```yaml
recording:
  output_dir: recordings
  max_queue_size: 1000
  compression: lz4
  criteria:
    periodic: {interval: 1}
  lane: 0
```

The recorder selects episodes whose ID is a multiple of the positive integer
`criteria.periodic.interval`, including episode zero. Choose `lz4` or `none`
for `compression`. The old `recording.enabled` field is rejected. The
[pack migration](../../scripts/README.md#migrate-020-packs-to-the-021-integration-schema)
removes a true switch and replaces a disabled block with `recording: null`.

`lane` is required. It selects one world by index in the run's roster
(`0 <= lane < identity.worlds`). The recording index and files under
`lane-<lane>/` identify that world for video export (`--lane`) and replay.
A resumed segment may select a different lane. Each recording retains
its original lane.

`run_hash` covers only `run.identity`. Checkpoints retain that identity and use
its `episodes` for the declared-horizon verdict. The envelope is stamped and
does not gate resume. Checkpoint cadence and recording settings may change on
any resume. Recovery cuts later recordings and staging files at the verified
checkpoint frontier. It uses only the recording roots admitted in the metrics
database and the selected checkpoint's saved recording root. Other directories,
including backups, are untouched. The new binding is stored before recording
can start. Changing `output_subdir` does not move sinks in an existing run tree.

`recording.output_dir` is relative to the run's checkpoint namespace.
The compiler rejects absolute paths, `..` and dot-prefixed components.
The first component must also avoid `writer.lock`, `checkpoint_save*.pt`, `checkpoint_ep*.pt`
and their `.sha256` digest names. For example, `recordings/checkpoint_saves.pt`
is allowed because only the top level holds checkpoint files.
The runner checks these rules again after resolving symbolic links.

The recording index stores locators relative to that namespace so replay can find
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
