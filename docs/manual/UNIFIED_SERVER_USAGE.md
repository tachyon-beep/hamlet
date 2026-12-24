# Unified server usage

The unified server starts a training thread and a separate live inference process. The viewer plays checkpoints from the selected training run and can follow one world while it trains. Start the Vue frontend in a second terminal.

## Start a run

Training and the live server [need Linux](../architecture/DECISIONS.md#where-hamlet-runs).

From the repository root, choose a configuration pack and level. Keep port 8766 if you want to
use the supplied viewer, which connects to no other.
The compiler gives each training lane an ID using the level's
[declared world count](../config-schemas/run.md). This level has eight lanes,
`w0` through `w7`.

```bash
uv run python scripts/run_demo.py \
  --config configs/default_curriculum --level L1_full_observability \
  --inference-port 8766 --watch-world w0 \
  --metrics-db runs/l1-demo/metrics.db --checkpoint-dir runs/l1-demo/checkpoints
```

`--watch-world w0` lets the viewer follow that world from the start. This level runs for 100,000
episodes and saves its first checkpoint after 5,000, or when you stop it. Until then the viewer
can follow training or play a fresh, untrained policy. For a short first run, use the
[README quick start](../../README.md#train-an-agent-and-watch-it).

The level's `run` declaration supplies the seed and the episode budget. Use
`--episodes N` to stop once the run has completed `N` episodes and `--run-seed S` to
train on another seed. The run records the declared, overridden and effective
values without editing the pack. See [launch overrides](../config-schemas/run.md#launch-overrides).
Use `--debug` for detailed logging. When you omit both output arguments, the
supervisor creates a timestamped directory using the pack’s configured output
subdirectory.

On a CPU, the number of threads can change the last digits of the trained weights. When you
compare two runs, give both the same number, for example by setting `OMP_NUM_THREADS=4`
and `MKL_NUM_THREADS=4` for each launch. A resume that finds another number, or another version of a library,
[says so and continues](../config-schemas/run.md#continue-with-another-version-or-machine).

## Record episodes for replay and video

The shipped levels set `recording: null`, so the command above records nothing.
[Replay](REPLAY_USAGE.md) and [video export](VIDEO_EXPORT_USAGE.md) need a run that
records. Before the first launch, copy the pack and replace that line under
`run.envelope` in the copy's `levels/L1_full_observability/run.yaml`.

```yaml
recording:
  output_dir: recordings
  max_queue_size: 1000
  compression: lz4
  criteria:
    periodic: {interval: 100}  # episodes 0, 100, 200 and so on
  lane: 0                      # the world to record, here w0
```

Point `--config` at the copy. Every field is required. See
[recording settings](../config-schemas/run.md#recording-settings). You can also add or remove the
block on an existing run and resume it. Episodes played without it stay unrecorded.

## Choose what the viewer shows

| Option | Effect |
| --- | --- |
| `--watch-world w0` | Let viewers follow world `w0` as it trains. It is also the first world shown and the only one a participant can follow. Without this option viewers get checkpoint play and recordings. |
| `--feed-bytes N` | Set the fixed size of the file that carries those decisions, 16 MiB by default and at least 64 KiB. The newest decisions replace the oldest. Needs `--watch-world`. |
| `--inference-view participant` | Send every connection only what the agent itself may know. The default, `operator`, sends everything. |

Training is the same whether or not anyone watches. See [watch training](REPLAY_USAGE.md#watch-training) and
[who is watching](REPLAY_USAGE.md#choose-who-is-watching).

## Open the viewer

In a second terminal, from the repository root:

```bash
cd frontend
npm ci
npm run dev
```

Open the URL that the development server prints and select **Connect**. The viewer needs a
[recent Node.js](../../frontend/README.md#prerequisites). Run `npm ci` again only when the
frontend's dependencies change.

Use `uv run tensorboard --logdir runs/l1-demo/tensorboard` to inspect training metrics.

## Resume or rewind

Before training, the server copies the pack's YAML declarations into `config_snapshot/`
and verifies their content against the compiled pack. It excludes the compiler cache.
If a permitted edit changes the configuration on resume, the server keeps the original
and writes `config_snapshot-<config_hash>/` beside it. This fingerprint covers relative
file paths and YAML text, including key order, spacing and comments. Line endings are
normalized. A repeated configuration reuses its verified copy. The training log names
the active snapshot. A failed copy or verification stops launch before a rewind can
remove earlier output.

Repeat the launch command with the same metrics database, checkpoint root and configuration
to continue from the latest publication. If you did not name those paths, as in the README quick
start, the run is in a dated folder and repeating the command starts a new run. Name the folder
to continue:

```bash
RUN=runs/L0_0_minimal/<date_time>
uv run scripts/run_demo.py --config configs/default_curriculum --level L0_0_minimal \
    --episodes 400 --inference-port 8766 \
    --metrics-db $RUN/metrics.db --checkpoint-dir $RUN/checkpoints
```

The log then says `Resumed from episode N`. Repeat `--run-seed` too: a run keeps the seed it
started on, and resume refuses a launch that selects another or leaves the override out.
The standalone viewer (`python -m townlet.demo.live_inference`) takes the same `--run-seed`.
Evaluation and policy transfer read the run seed from the checkpoint.
The `--seed` option on `evaluate_policy.py` sets the separate evaluation seed.
See [which tools are told the seed](../config-schemas/run.md#which-tools-are-told-the-seed).

`--episodes N` stops the launch once the run has completed `N` episodes in total, counting
earlier launches. It does not change the horizon the level declares. Raise it to continue.
Without it, a resume runs to the declared horizon.

The run declaration beside the database records the
persistent run ID and ordered world roster. Resume checks those worlds against the compiled
run. When moving a run, keep the declaration, database, checkpoints and SHA-256 sidecars
together. If recording is enabled, keep the recording index beside the database for replay.

A checkpoint filename records a positive save sequence and the next zero-based
batch episode. For example, `checkpoint_save00001_next05000.pt` is save 1
after 5,000 completed episodes. The runner selects the greatest numeric save
sequence in the run and verifies the digest, source and both numbers against
the payload. The digest shows that the file is intact, not who made it. The runner
[reads it as data](../../SECURITY.md#trust-boundaries). A periodic save and a final save can share an episode boundary.

**Rewinding deletes data.** `--rewind-to-sequence N` resumes from save N and permanently removes
every later checkpoint, metrics row, recording and TensorBoard event. It does not create a
branch. To keep the later work, stop the run and copy its whole directory first. `training.log`
keeps every launch.

## Find the artifacts

For the command above, the run directory contains these paths. The directory suffix under `checkpoints/` and `tensorboard/` is the SHA-256 digest of the run ID.

```text
runs/l1-demo/
├── metrics.db
├── metrics.db.run.json
├── metrics.db.feed            # only with --watch-world
├── training.log
├── config_snapshot/
├── checkpoints/
│   └── run-<digest>/
│       ├── checkpoint_save00001_next05000.pt
│       └── checkpoint_save00001_next05000.pt.sha256
└── tensorboard/
    └── run-<digest>/
        └── events.out.tfevents...
```

With a [recording block](#record-episodes-for-replay-and-video), the recorder writes to `checkpoints/run-<digest>/<output_dir>/run-<digest>/lane-0/`, where `<output_dir>` is the run’s `recording.output_dir`, and indexes the recordings in `metrics.db.recordings.sqlite3` beside the database.

Each writer lock sits at its normal path when its directory already exists. Otherwise it is a hidden `.townlet-<hash>.lock` in the nearest existing parent directory, and it stays there for the run. Locks hold only the writer’s PID.

## If the viewer cannot connect or finds nothing

- **It cannot connect.** The frontend always connects to port 8766, which is fixed in
  `frontend/src/stores/simulation.js`. Another `--inference-port` serves only clients that let
  you choose the port. If port 8766 is occupied, stop the program that holds it.
- **It reports no checkpoints.** Check the selected metrics database and checkpoint root, and
  confirm that training has published a file with its sidecar.

## Log what happens to items

Set `HAMLET_DEBUG_ITEMS=1` and pass `--debug` to print a line in the terminal each time an item
of the training worlds spawns or is removed, or a replacement is refused. The line gives the time, the
event (`spawn_item`, `despawn_item` or `replacement_refused`), the item and its world. These lines do not go to `training.log`.

## Stop training

Press Ctrl+C once in the supervisor terminal and wait for it to save.

The launch ends by itself when training completes, and the viewer stops with it. Connected viewers first receive
what is already known, within two seconds. To watch checkpoints or recordings afterwards, start
`uv run python -m townlet.demo.live_inference` with the same database and checkpoint directory.

### Options of the standalone viewer

Only the standalone viewer has these options. The others that begin with `--viewer-` replace one setting of the
level's [`evaluation`](../config-schemas/evaluation.md#running-a-policy) declaration for this viewer. They change what
it plays and never the run.

| Option | Effect |
| --- | --- |
| `--port N` | Listen on another port, 8766 by default. The supplied frontend connects only to 8766. |
| `--step-delay SECONDS` | Set the time between decisions at speed 1, 0.2 by default. 0 plays without a wait. Each connection's speed setting divides it. |
| `--viewer-seed N` | Replace `seed`. It seeds `mc_dropout` and fresh curiosity. It does not change the worlds, and a `greedy_eval` policy makes the same choices with any value. To name the seed the run trained on, use `--run-seed`. |
| `--viewer-episode-cap N` | End a played episode after N decisions. The default is the level's time limit. |
| `--viewer-epsilon X` | Replace `epsilon`, the chance from 0 to 1 of a random legal action. |
| `--viewer-policy-mode MODE` | Replace `policy_mode`: `greedy_eval` or `mc_dropout`. |
| `--viewer-reward-metric METRIC` | Replace `reward_metric`, the reward total that the viewer reports: `extrinsic`, `intrinsic`, `shaping` or `total`. |
| `--viewer-curiosity-initialization KIND` | Replace `curiosity_initialization`: `fresh` or `source_snapshot`. |
| `--viewer-curiosity-update-policy POLICY` | Replace `curiosity_update_policy`: `reward_statistics_only`, `read_only` or `local_learning`. |
| `--viewer-curiosity-source-world-ids ID ...` | Name one training world for each viewer world, in order, when each world has its own curiosity and it starts from a `source_snapshot`. |

## Security

The inference server has no authentication. `--inference-view participant` limits what every connection receives,
and does not control who connects. It listens on loopback (`127.0.0.1`) unless you pass
`--inference-host`, and the frontend dev server also binds loopback only. Widen the host only on a
trusted network. See [SECURITY.md](../../SECURITY.md).
