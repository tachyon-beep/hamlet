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

Write `seed` as a YAML integer from 0 through 18446744073709551615 (2⁶⁴ − 1).
`episodes`, `worlds` and `level.episode.time_limit` require positive YAML integers
that fit the signed 64-bit counters used in training and storage (at most 2⁶³ − 1).
The same upper bound applies to `--episodes`, which also accepts zero.
Booleans, quoted numbers and floating-point numbers are refused. The declared
episode horizon controls PER beta annealing and the end-of-horizon learner
verdict. An explicit `--episodes` changes the launch stop bound only.
A launch can also select another seed. See [launch overrides](#launch-overrides).

The compiler derives an ordered training roster from `run.identity.worlds`.
Validation checks membership without allocating a list of every lane. Training
and detailed inspection expand the list when needed.
The example above has eight lanes, `w0` through `w7`. Lane 10 in a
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
`levels.<level>.world_roster.world_ids` for the whole pack. For a large
batch, use the summary table first. Level detail and JSON require space
for every world ID even if you never start training. Training records
the same ordered roster in `<metrics-db>.run.json` and in the native checkpoint
world state. Resume checks the saved roster against the compiled run.

## Training preflight

Read the selected level's preflight in the trainer console before training opens
the run outputs. It lists the declared seed and horizon, their source files,
the effective seed and stop bound after overrides, run and resume identities,
and the maximum live transitions from the start. The bound is the episode stop
multiplied by worlds and ticks per episode, limited by any live transition budget.
Early endings can reduce the actual work.

Once the trainer has accepted a save, read `Remaining training opportunity`.
It starts from the saved clocks and replay occupancy, subtracts work already
done and accounts for whole ticks, guaranteed stops, replay eligibility and
update cadence. Review the limiting factors before interpreting a short run.

Check which brain was selected, including any level replacement, and review
the action, interaction and rule order. The trainer repeats that level's
[static warnings and resource estimates](../compiler-diagnostics.md#inspect-a-successful-compilation).
They are available even on a cache hit or when the selected episode stop is zero.

## Launch overrides

`scripts/run_demo.py` accepts these launch settings without editing the pack
or its compiled artifact.

| Flag | Replaces | Scope |
| --- | --- | --- |
| `--run-seed S` | `run.identity.seed` | The run. Resume must select the same seed. |
| `--episodes N` | the launch stop bound | One launch. Each resume states its own. |
| `--max-world-steps B` | the live transition limit | One launch, counting retained work from the start of the run. |

At startup the server checks the pack again and applies the requested overrides
to those declarations. The trainer saves a verified copy in the run directory.
The viewer it launches reads that copy, so editing the pack during training
cannot change what the viewer runs.

A standalone viewer uses `--episodes` to set the progress scale. If you omit
it, the viewer reads the recorded episode bound at startup and reports an
error if that record is corrupt. When no training launch exists, the viewer
uses the level's declared horizon. The independent `--viewer-episode-cap`
limits the length of one game in ticks.

```bash
uv run scripts/run_demo.py --config configs/default_curriculum --level L0_0_minimal \
    --run-seed 7 --episodes 200 --inference-port 8766
```

`--run-seed S` sets the training seed for that launch. `S` must fit the same
unsigned 64-bit range as the authored seed and differ from the level’s
`evaluation.seed`. If the pack declares 42, `--run-seed 41` gives the same
training streams, `run_hash`, world execution identity and resume identity
as editing `run.identity.seed` to 41. Each checkpoint records 41.
The override preserves the pack’s `config_hash` and `config_snapshot/`.
A later launch without the flag selects 42 and cannot resume the seed-41 run.

Renaming the file within its level changes the source fingerprint and keeps
the same run and resume identities. Editing visibility can keep `run_hash`
while changing `level_hash` and preventing resume. See the
[compiler’s identity examples](../architecture/COMPILER.md#9-identity-and-hashes).

`--episodes N` stops the launch after `N` completed batch episodes. The
declared horizon stays `run.identity.episodes`: it still sets PER beta annealing
and the end-of-horizon verdict, and it stays in `run_hash`. A short launch is
therefore the start of the declared run, not the run of a pack that declares `N`
episodes. To get that run, edit `run.identity.episodes` in a pack copy.

Every launch that trains writes one record, overridden or not. It is the
`launch_overrides` key of the metrics database's `system_state` and a
`Launch overrides:` line in `training.log`. The launch's first completed episode
adds the TensorBoard text `Training/Launch_Overrides`.

```json
{"schema_version": 1,
 "seed": {"declared": 42, "override": 7, "effective": 7},
 "episodes": {"declared": 10000, "override": 200, "effective": 200}}
```

`override` is `null` when the launch gave no flag, and `effective` then equals
`declared`. The database holds the latest launch's record, `training.log` holds
every launch's. The existing `effective_telemetry` record and the HParams
`run_hash` also carry the effective seed.

Resume compares the seed the run trained on, from its checkpoint, with the seed
the launch selects. A different seed is refused before any output changes, and
so is a resume that leaves `--run-seed` out: the launch command is repeated in
full, as for the pack. Raise `--episodes` on resume to extend the run. Without
`--episodes` a resume continues to the declared horizon.

### What a save represents

Use `--episodes 0` on a fresh run to inspect an initial policy. Its receipt
says `inspection`, with zero learner updates. The checkpoint is available to
[evaluation](evaluation.md). A positive live budget must fit a whole tick
before any world takes a step. To continue, raise the cumulative limits on
resume. Passing the same exhausted limit again leaves the save in place.

For four worlds that each run 32 ticks, with flat replay minimum and batch
size eight and training every four ticks, a one-episode launch gives

| Budget | Stop reason | Ticks | Live transitions | Updates | Unused | Exit |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `no_fitting_tick` | 0 | 0 | 0 | 1 | 2 |
| 5 | `budget_cut` | 1 | 4 | 0 | 1 | 0 |
| 128 | `budget_reached` | 32 | 128 | 8 | 0 | 0 |

Read `runner.result` after `DemoRunner.run()`. The demo and headless
worker share its status and exit code. The worker writes `no_work.json`
for the first case, `train_summary.json` for the next two and
`inspection.json` for a zero-episode inspection. The database stores its
latest recorded receipt under `system_state.training_receipt`. Keys starting
with `townlet.launch:` preserve individual launch receipts. A read-only
repeat can report new requested limits and zero work without changing the
database. The worker also checks the original launch that published the save.

* `starting` gives the accepted clocks at launch. `attempted` and `retained`
  are increments since that point. `lifetime` equals starting plus retained.
* `vector_ticks`, `eligible_transitions`, `completed_batch_episodes` and
  `optimizer_updates` count different things. Predictor rows and minibatches
  have separate counters. `replay_rows` is current occupancy after eviction.
* A budget cut can retain useful replay while leaving unfinished worlds
  without a score. `diagnosis` explains why the launch retained no updates.
  A complete, uncut declared horizon with zero updates fails training.
  `budget_cut_digest` is null before the first cut. Each cut extends the
  digest with its batch episode and requested live transition budget.
  An interrupted open batch leaves the digest unchanged.
* To describe an earlier save after a later launch, read that checkpoint's
  verified `training_evidence`. Its effective seed, limits, clocks,
  cut and interruption counts belong to that publication. An intermediate
  publication reports `boundary`. The latest database receipt describes
  the latest launch and includes the exact published checkpoint reference.

### Which tools are told the seed

One rule covers every tool that meets a run trained on an overridden seed.

| Tool | Learns the run seed from |
| --- | --- |
| `scripts/run_demo.py`: first launch, resume and the viewer it starts | `--run-seed S` |
| `uv run python -m townlet.demo.live_inference` | `--run-seed S` |
| `scripts/evaluate_policy.py` | the checkpoint |
| Policy transfer, for its source checkpoint | the checkpoint |

A tool that starts before it holds a checkpoint is told the seed with
`--run-seed`, and each checkpoint then verifies it. Training, resume and both
viewers build their worlds before they read a checkpoint. A wrong or missing
`--run-seed` is refused, and the message names the seed the run trained on and
the flag to pass.

A tool that already holds a checkpoint follows the checkpoint's recorded seed.
Evaluation and policy transfer use the checkpoint's `run_identity.seed`
to select the original run. Neither needs `--run-seed` or a separate copy
of the pack. When that seed differs from the pack's declared seed, the
tool reports the difference on stderr.

```text
Run seed 7, from the checkpoint; the pack declares 42. Level 'L0_0_minimal' is read on the checkpoint's seed.
```

The [evaluation report](evaluation.md#report-identity) records the training
seed in `seeds.training` and includes it in `run_hash`. Use
`evaluate_policy.py --seed` to choose the evaluation seed. In
`policy-evaluation-v16`, `randomness` records which seed each simulation
and dropout stream used.

Evaluation and transfer therefore no longer compare a checkpoint with the
pack's declared seed. That is sound because a launch with `--run-seed S` and a
pack that declares `S` are the same run by construction, so the declared seed
says nothing about a checkpoint that an override could not also produce.
Everything else still gates against the pack: the run's `worlds` and
`episodes`, which stay in `run_hash`, and every other identity hash.

`scripts/compare_runs.py` evaluates each side this way. A checkpoint given for a
pack that differs from its own only in the declared seed is read on the
checkpoint's seed. The declared seed therefore no longer tells two runs apart,
so the comparison refuses one policy given for both sides and names its run
and training seed. Each side's `training_seed` and `source_run_id` in the
comparison report name the run that was measured.

The seed is trusted only after the checkpoint has been verified:

- the SHA-256 sidecar matches the file, which shows that it is intact but not who made it;
- `run_hash` is the hash of the checkpoint's `run_identity`;
- the saved world's `training_seed` equals `run_identity.seed`;
- the saved world's execution identity is the one computed from the
  checkpoint's own hashes, its world roster and that seed.

A checkpoint whose seed was changed without all of these is refused. The
evaluation seed must still differ from the training seed: evaluation refuses a
checkpoint whose seed equals the level's `evaluation.seed` or the `--seed`
override.

## Checkpoints and recordings

Native resume checks the [replay reward columns](learner.md#replay) and
their ordered term identities against the selected reward program,
including delivery. A changed calculation, missing evidence or stale
layout fails before replay installation. Matching observation sizes or
payment totals alone cannot make a save compatible.

`checkpoint_interval` counts completed batch episodes. `output_subdir` names
the folder for a new server launch without explicit output locations.

In `checkpoint_save00001_next00014.pt`, save 1 follows 14 completed batch
episodes. Resume starts at episode 14. Episodes are numbered from zero, so
the last completed episode was 13. An initial save has `next00000`.
Several saves can capture the same boundary. For `--rewind-to-sequence`,
use the save number. Keep the matching `.pt.sha256` digest with each file.
Every command [reads a save as data](../../SECURITY.md#trust-boundaries) and
runs no code from it. The digest shows that the file is intact. It does not
show who made it.
The loader checks both numbers against the saved state. If a save stops
after writing the digest, resume removes that incomplete save before
reusing its number. A direct retry must use the same episode boundary
while the digest remains.

Checkpoint format 43 saves at the initial boundary or after a completed
batch episode. It preserves the live Python, Torch CPU and participating CUDA
generator states alongside learner and replay state. On resume, each world
starts the next episode from its recorded seed, ID and accepted sequence.
The loader checks `command_draw_domain` and `vfs_random_state` against that
binding before installing the save. It also compares `expression_semantics`,
the rules by which commands read state, and names both versions if they differ. Invocation counts and delayed commands
are local to the episode. A clean shutdown during an episode discards that
open episode. Resume replays it from the accepted boundary. Use the matching
software version to inspect earlier saves.

### What saves cost

Hamlet keeps every save. No setting limits their number, and only
[`--rewind-to-sequence`](../manual/UNIFIED_SERVER_USAGE.md#resume-or-rewind)
removes any: those after the save it returns to. A run publishes a save every
`checkpoint_interval` batch episodes, and usually another each time it stops
between two of them. Plan the disk space for all of them.

The replay buffer makes a save grow. Each save holds every transition in the
buffer, up to `learner.replay.capacity`. Each transition holds two compact
observations, the legal actions, the evidence for its reward and a few small
fields. The rest of the save is mainly the networks and their optimisers. It stays
about the same size once learning has started.

| `L0_0_minimal` of the default curriculum | Transitions held | Size of one save |
| --- | --- | --- |
| Before the first | 0 | 5.8 MB, measured |
| After 10 batch episodes | 4,538 | 18.2 MB, measured |
| After 20 | 9,592 | 23.2 MB, measured |
| After 30 | 15,019 | 28.2 MB, measured |
| After 43 | 22,829 | 35.4 MB, measured |
| Full buffer | 100,000 | About 107 MB, computed |

The measured saves come from one run on a CPU, stopped and resumed at each size, with
the declared seed 42 and eight worlds.
The computed size is 14.3 MB for the rest of the save plus 928 bytes for each
transition. This level declares 10,000 batch episodes with a save every 1,000. If the buffer
is full at each of those ten saves, a whole run needs about 1.1 GB. A megabyte
here is 1,000,000 bytes. A level with wider observations or a larger buffer needs more.

Publishing a save also reads the previous one in full to check it, so larger
saves take longer to write.

### Continue with another version or machine

Exact continuation is promised only on the same [execution profile](../architecture/RUNTIME.md#81-what-is-promised):
the versions of Hamlet and its libraries, the device, and the CPU's instruction set and
thread count. A resume that differs in one of these still runs. It first prints a line for
each difference, once per launch:

```text
CPU thread count changed from 4 to 1 since the save. Exact continuation is not promised from episode 14.
```

To keep the promise, stop the run, restore the old value and rewind to a save from before
the change. For the thread count, set `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to it before the launch.
Where they differ, PyTorch follows `MKL_NUM_THREADS`.
A save from another device is refused.

The save's `execution_profiles` and the same key of the database's `system_state` list each
profile with the first batch episode that used it. A second entry marks the change.

```bash
python -m sqlite3 path/to/metrics.db "SELECT value FROM system_state WHERE key='execution_profiles'"
```

A metrics database from 0.3.0 has no such key. Its format is the same, so it still opens. Its run
cannot continue, because saves from 0.3.0 are refused.

### Find where a run stopped

Every error that stops training ends with a line that names the run, the
experiment, the level, the batch and the last safe save:

```text
run=run-6f0c experiment=9a41 level=L0_0_minimal batch=1 safe save=/runs/demo/checkpoints/run-51de/checkpoint_save00001_next00001.pt sequence=1 transitions=32
```

`batch` counts from zero. Start the run again to continue from that save.

| `safe save` | Meaning |
| --- | --- |
| A path | A resume starts here. `transitions` is the experience that the save holds. It is missing when the save itself could not be restored. |
| `none` | The run stopped before its first save |
| `not selected` | The launch could not accept a save of this run. The error says why. |

### Diagnosing a failed decision

Read the exception chain in the trainer's private console. Follow the
expression stack to the YAML source, phase, failing operation and operands.
Look for the run ID, experiment fingerprint, level, world, actor and
decision tick. Batch and decision tick start at zero. The world's
`episode` is its accepted sequence, starting at one. A sampled operand
is the value used by that calculation. For an exhausted mask, inspect
each disabled or blocked choice and the bound state of each reported
predicate. A terminal world needs no next choice.

For example, on a stream of 32 decisions per episode, a reward of
`1.0 / (63.0 - position_in_stream)` fails at `position_in_stream=63.0`
with `denominator=0.0`. The second episode reports `batch=1`,
`episode=2` and `tick=30`. With a checkpoint every episode, `safe save`
points to the publication after 32 transitions. Inspect its matching
digest and the failed launch's receipt. The latter includes the 30
additional completed decisions as attempted work. The incomplete batch
contributes no episode score, replay in the save or public recording.

Keep diagnostic traces private. They can include engine-only inputs and
paths. Keep the original pack snapshot, metrics database, checkpoint root,
recordings and digest together. Resuming the unchanged run from that save
repeats the same fault. Use a new run directory for a corrected reward.
Trying to install the original save under that changed identity fails
before the trainer rewrites the saved run.

An ordinary shutdown discards an open batch, including its provisional
recording frames. For the same stream with updates every four ticks from
tick four, stopping after decision 62 attempts 15 updates and retains eight.
Resume starts at decision 33. A deliberate budget of 62 retains 15 updates
and records the second world episode as a budget cut.

### Recording settings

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

`max_queue_size` is the number of frames and episode ends that can wait for
the writer. A separate thread writes the files, so that training does not wait
for the disk. The next episode's frames collect in the queue while an episode
is written. Allow for at least one whole episode. A larger queue uses more memory
and changes nothing else.

**A recording that fails stops training.** The error starts with `Recording
failed` and names the cause and the setting involved. It also names the
[last safe save](#find-where-a-run-stopped).

| Cause | Setting | What to do |
| --- | --- | --- |
| The queue is full | `max_queue_size` | Raise it, or write to a faster disk |
| A file could not be written or indexed | `output_dir` | Free some space or repair the folder |

A write can fail after the last episode, so a run can finish training and still
end with this error. Correct the setting and start the run again. It continues
from the last safe save. The [live view](../manual/UNIFIED_SERVER_USAGE.md#choose-what-the-viewer-shows)
never stops training.

`lane` is required. It selects one world by index in the run's roster
(`0 <= lane < identity.worlds`). The recording index and files under
`lane-<lane>/` identify that world for video export (`--lane`) and replay.
A resumed segment may select a different lane. Each recording retains
its original lane.

`run_hash` covers only `run.identity`, with the launch's seed when `--run-seed`
selects one. Checkpoints retain that identity and use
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
