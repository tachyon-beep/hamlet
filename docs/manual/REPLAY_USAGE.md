# Episode Replay System - Usage Guide

## Quick Start

Below, `RUN_ID` is the training run ID and `RECORDINGS_ROOT` is that run's checkpoint namespace
(for example `runs/l1-demo/checkpoints/run-<digest>/`).

### 1. Start Inference Server with Replay Support

Replay needs no extra flag. Every viewer launch names the run's metrics database
(`--source-db` for `python -m townlet.demo.live_inference`; `run_demo.py` and the unified server
pass their own). That database records where the run's recordings live: its run sink binding
admits the run's recording roots, and the recording index locates every recording relative to the
run's checkpoint namespace (`checkpoints/run-<digest>/`). A run trained with
`run.envelope.recording` enabled is therefore replayable from any launch that serves it:

```bash
uv run python -m townlet.demo.live_inference \
    --checkpoint-dir runs/l1-demo/checkpoints \
    --source-db runs/l1-demo/metrics.db \
    --config configs/default_curriculum --level L1_full_observability
```

For a run trained with `run_demo.py --run-seed S`, add `--run-seed S`: the viewer is told
the seed and each checkpoint verifies it.

Every admitted root shares that one base, so the list covers recordings from every root the run
has written to (a resumed run may have moved `output_dir`).

### 2. Connect Frontend

```bash
cd frontend
npm ci
npm run dev
# Open http://127.0.0.1:5173 and select Connect (the dev server listens on loopback only)
```

The viewer's **Recordings** panel lists the served run's recordings and follows the one you choose.
Choose policy play or training as the source to leave it.

## Watch Training

Training can show one world while it learns. Name the world at launch:

```bash
uv run scripts/run_demo.py --config configs/default_curriculum --level L0_0_minimal \
    --inference-port 8766 --watch-world w0
```

The trainer copies each decision of that world into a file beside the metrics database
(`metrics.db.feed`). The file has a fixed size, 16 MiB unless `--feed-bytes` sets another, and the
newest decisions replace the oldest. Nothing waits for a reader, so training is the same with no
viewer, a slow one or one that was killed. Without `--watch-world` there is no feed.

A process that is stopped while it reads the metrics database cannot fail the run either. The trainer waits for it
for up to five seconds when it closes, logs a warning and leaves `metrics.db-wal` beside the database. Keep that file. It
holds results, and the next launch takes it in. Export tools that need a closed database say so and give the command
that closes it.

A decision has a standing, and a later message can change it:

| Status | Meaning |
| --- | --- |
| `observed` | The learner took the decision. Its batch is still open. |
| `accepted` | The learner accepted the batch. No save holds it yet. |
| `retained` | A save holds it. |
| `withdrawn` | It was discarded by a shutdown, a failure, a crash or a rewind. It counts towards no total. |

The run's database keeps every attempt and why it was withdrawn. When a discarded batch is played
again, its decisions keep their run, level, world, world episode, actor and tick. The `attempt` differs.

Another world can be chosen while training runs, if nobody else on this server is following the current one. The trainer
changes at its next batch, and the connection then receives a new source from its first decision on. If the new feed
cannot be opened, the trainer logs the reason and stays with the present world.

## Choose Who Is Watching

`--inference-view` (`--view` for `townlet.demo.live_inference`) sets what every connection of a
launch receives. No command can widen it.

- `operator` is the default and sends everything.
- `participant` sends what the agent itself may know: its entry inputs, legal actions, choice, payment
  and the public result, in the world named by `--watch-world`. Other variables, effects, requirement
  texts, scores and reward terms are removed before anything is sent. `source.withheld` is true, without
  naming what is missing. Where a whole list is withheld it is `null`, and an empty list means that there are none:
  `offers` and `dependencies` in `source`, `blocked` in `substrate` and `grid`, `grid.affordances` for a recording,
  `presentation.affordances`, `events.matched` and the `events` of `episode_end`. Under global vision the agent sees every
  wall and offer, so they are listed. The policy gets a row for every slot, so `observation` has every row, but a row
  is named after its slot, as in `affordance[2].presence`, where the entity's name would tell of something unseen.
  An offer, and a variable that belongs to it, is named exactly when `offers` lists it: under global vision, when either
  observation of the decision shows it, or once the agent has used it. A variable of an item group is named when an
  observation shows one of its rows. Wall regions are named only under global vision. If an offer refused the agent
  before another one resolved, only the operator learns of it.

## WebSocket Protocol 7.1.0

Every server message has a `type` and `"protocol": "7.1.0"`. The viewer refuses any other version.
Each connection has its own source, place, speed and pause. A slow client delays only itself.

### Sources

The first message says what the connection follows. It is sent again when the source, the offers'
places, the pause or the speed changes, and when the source ends.

```javascript
{
  "type": "source", "protocol": "7.1.0",
  "source_id": "4be1…",
  "kind": "training",            // training, checkpoint, fresh_policy or recording
  "run_id": "run-…", "level": "L0_0_minimal", "world_id": "w0", "lane": 0,
  "view": "operator", "withheld": false,
  "worlds": ["w0", "w1"],        // the worlds this view may follow
  "offers": [{"name": "SLEEP", "label": "Sleep", "coordinates": [2, 0]}],
  "dependencies": [{"variable": "energy", "writer": "SLEEP", "kind": "affordance", "reads": ["energy"]}],
  "retained_range": {"first": 0, "last": 41},   // null before the first decision
  "ended": null,                 // complete, unrecorded or unknown
  "playback": {"paused": false, "speed": 1.0}
}
```

A new connection follows training if the run writes a feed, and otherwise plays the latest save, or a
fresh policy before the first save. `dependencies` lists what the pack's declarations could change. `reads` names
the variables that the writer reads for that change: in its value, its conditions and the functions it calls. None of it
says what did change on a tick, and a participant receives `null`. Policy play takes a decision only when
somebody asks for one that nobody has seen yet. Loading a newer save starts a new source.

`ended` is `null` while the source may show another decision and `complete` when it cannot. It is `unrecorded` if
training goes on but its decisions can no longer be written, for example because of a disk error. A later `status` can still
settle the decisions already shown. It is `unknown` if
the trainer stopped without closing its feed, for example because it was killed. Its last decisions keep their
status, because only the next launch settles whether that work was kept or withdrawn.

When training completes, the server sends each connection the changes of standing it knows of. A connection that is
following training and not paused also gets the remaining decisions. The server then closes with code 1001. All
of this takes at most two seconds. A client that does not read is cut off.

### Commands

| Command | Effect |
| --- | --- |
| `{"command": "follow", "kind": "training", "world_id": "w1"}` | Follow a source. `kind` can also be `checkpoint` or `fresh_policy`. |
| `{"command": "follow", "kind": "recording", "world_id": "w1", "episode": 100}` | Follow a recording. It waits on its first decision. |
| `{"command": "pause"}` | Hold the view. Training goes on. |
| `{"command": "resume"}` | Go on from the decision on screen. |
| `{"command": "step"}` | Hold the view and show exactly one more decision. |
| `{"command": "seek", "cursor": 25}` | Go to a decision that the source still holds. |
| `{"command": "speed", "value": 2.0}` | Multiply the launch's pace, for this connection. |
| `{"command": "list_recordings", "filters": {…}}` | List the run's recordings. |
| `{"command": "refresh_checkpoint"}` | Load a newer save if there is one, and leave a recording. The save is checked before the open episode ends. |
| `{"command": "toggle_auto_checkpoint"}` | Look for a newer save before each episode of policy play. |

Following the present source again answers with `source` and keeps the place, the pause and the speed. Use `seek` to go to
the newest decision. A `follow` of another source joins it at its newest decision, or a recording at its first.

The last two affect every connection. A command that cannot be carried out is answered with
`{"type": "refused", "command": …, "reason": …}`, and the connection stays open.

### Decisions

Each decision is one `state_update`. This one comes from a recording and is shortened.

```javascript
{
  "type": "state_update", "protocol": "7.1.0",
  "source_id": "recording-…", "cursor": 25, "latest_cursor": 49,
  "decision": {
    "run_id": "run-…", "level": "L1_full_observability", "world_id": "w0", "world_episode": 101, "actor": 0, "tick": 25,
    "attempt": "9f3c…", "status": "retained",
    "optimizer_updates": null,   // the learner updates behind the choice
    "stage": null                // the practice stage's name, on a level that declares practice
  },
  "entry": {                     // what the agent had when it chose
    "observation": null, "action_masks": [true, true, true, false, false],
    "q_values": [0.1, 0.2, 0.3, 0.4, 0.5], "epsilon": 0.0, "position": [3, 3]
  },
  "successor": {                 // what the choice led to
    "observation": null, "action_masks": [true, false, true, true, false], "position": [3, 4]
  },
  "resolution": {"attempted": "INTERACT", "resolved": "Job", "fell_through": null},
  "offers": [
    {"name": "Job", "available": null, "occupied_ticks": 6, "arrivals": 3, "uncounted": null,
     "interaction_ticks": 4, "interruptions": 2, "completions": 0}
  ],
  "totals": {"provisional": 0.0, "accepted": 0.0, "retained": 25.0},
  "reward": 1.0, "cumulative_total_reward": 25.0,
  "episode_id": 100,
  "replay_metadata": {"total_steps": 50, "current_step": 25, "total_reward": 123.4}
  // and the grid, meters, reward terms, events, interaction, effects and measurements
}
```

In training and policy play, `observation` is a list of `{name, value}` and `fell_through` is a list of
`{offer, reason}`. Recording format 11 holds neither, nor which offers were available or the learner
updates. Those fields are `null`, which means not recorded. A participant's `fell_through` is always `null`.

`offers` counts since the start of the world's episode. `occupied_ticks` counts the decisions that ended at the offer
and `arrivals` those of them that began elsewhere. A recording gives the same counts as the live feed, worked out from its
recorded start and positions. Both counts are `null` in a world without places. `uncounted` then gives the reason, and
is `null` otherwise. `totals` holds the episode's delivered payment once,
under its present standing. `reward` and `cumulative_total_reward` are what the brain received.
`step_reward` and `cumulative_reward` follow the evaluation's `reward_metric` in policy play and the delivered total elsewhere.
`reward_inputs` gives each term's ID, ledger, eligibility, value, weight and contribution. Novelty includes its
raw reading, runtime scale, base weight, base-weighted reading and expression weight. A null `base_weight` means that
the provider is disabled. `adjustment_reward` is the effect of the authored delivery expression.
`composition_reward` accounts for rounding.

`events` carries matching IDs, the selected stop if present, world, actor and ticks. `measurements` at the final
frame reports the author's [selected readings and aggregate counts](../config-schemas/measures.md). A run without
declarations has no measures. The viewer gets the selected level's active period from `connected.day_length`.
`temporal.time_of_day` is the clock at the decision and `agent_age` counts ticks through the successor.

`substrate` declares `kind` and `rank` plus the geometry and its rules. Grids carry `sizes`, `boundaries`,
`distance_metric`, `topology`, `diagonals` and `blocked`. Continuous substrates carry `bounds`, `boundary`,
`distance_metric`, `movement_delta` and `interaction_radius`. Aspatial substrates have rank zero and no geometry.
Only rank-2 grids send `grid`, whose `blocked` lists walls as zero-based `[x, y]` pairs with x increasing rightward
and y downward. Other substrates send `grid: null`.

### Changes and Gaps

```javascript
// An attempt changed standing. It covers the decisions from first_cursor to last_cursor.
{"type": "status", "source_id": "4be1…", "attempt": "9f3c…", "status": "retained",
 "world_episode": 7, "reason": null,
 "first_cursor": 32, "last_cursor": 63, "totals": {"provisional": 0.0, "accepted": 0.0, "retained": 25.0}}

// Decisions that this connection will not receive.
{"type": "gap", "source_id": "4be1…", "first_cursor": 64, "last_cursor": 80, "reason": "overwritten"}
```

`world_episode` is the source's world's episode in that attempt. `reason` says why an attempt was withdrawn: `shutdown`,
`failure`, `crash` or `rewind`. It is `null` for any other status and always `null` for a participant.

A `status` whose cursors and totals are `null` concerns an attempt whose decisions this source may never have held. A new
connection to training receives one for each of the run's last 20 withdrawn attempts. If there were more, a `gap` with `null`
cursors and the reason `earlier withdrawn attempts are not listed` comes first. After a change of world or a new launch, a
connection also receives one when the standing changes of an attempt that it was shown before, usually to `retained`.

A gap's other reasons are `overwritten`, `not recorded`, `the source changed` and `the viewer stopped`. The server never
fills one in.

### Other Messages

- `connected` describes the pack: `meters`, `presentation`, `day_length`, `substrate`, `action_labels` (display labels)
  and `action_names` (canonical names), both keyed by action index.
- `episode_start` and `episode_end` frame policy play and name their `source_id`. `episode_start` also reports the
  simulated worlds, their episode sequences and the
  [seeds used for simulation and policy draws](../config-schemas/evaluation.md#pairing-and-isolation).
- `model_loaded` and `auto_checkpoint_mode` report the two shared commands.
- `save_refused` says that the latest save cannot be served, so policy play keeps the policy it has. `model` is the
  file's name without its extension, `episode` counts the episodes before the save and `reason` says what is wrong.
  The first two are `null` when the store holds a file whose name does not say. A participant gets `episode`, and
  `reason: null`. The message is sent once for each such save, and to every new connection, until a `model_loaded`.

### List Available Recordings

The list covers every world the served run recorded, newest episode first. A run records the world declared by
`run.envelope.recording.lane`. A resumed run may have recorded another.

```javascript
// Request
{
  "command": "list_recordings",
  "filters": {
    "stage": 2,               // Optional: curriculum stage
    "reason": "periodic",     // Optional: recording reason, always periodic at present
    "min_reward": 100.0,      // Optional: least delivered reward
    "max_reward": 500.0,      // Optional: greatest delivered reward
    "limit": 50               // Optional: most rows, a positive integer (default 100)
  }                           // A participant can use only min_reward, max_reward and limit
}

// Response
{
  "type": "recordings_list", "protocol": "7.1.0",
  "recordings": [
    {
      "run_id": "run-…", "world_id": "w0", "lane": 0, "episode_id": 100,
      "live_transitions": 50, "total_reward": 123.4, "curriculum_stage": 2,
      "recording_reason": "periodic", "timestamp": 1699123456.78,
      "file_path": "recordings/run-…/lane-0/episode_000100.msgpack.lz4",
      "file_size_bytes": 8192, "compressed_size_bytes": 5432
    }
  ]
}
```

Follow a row by its `world_id` and `episode_id`:

```javascript
ws.send(JSON.stringify({command: "follow", kind: "recording", world_id: row.world_id, episode: row.episode_id}));
ws.send(JSON.stringify({command: "speed", value: 0.5}));  // Half speed
ws.send(JSON.stringify({command: "resume"}));
```

## Implementation Details

### Storage Format

- Recordings contain MessagePack. The default `compression: lz4` writes `episode_{id:06d}.msgpack.lz4`. Set `compression: none` to write raw `episode_{id:06d}.msgpack`.
- Format 11 stores the world and episode identities, closure reason,
  selected stop, measurements and reward ledger. Every step includes
  the realised reward inputs, interaction, active effects, matched events
  and both the entry and successor action masks. The reader checks terms
  and component totals in their original calculation order. In a measured
  episode, each sample count plus exclusions equals `measurements.world_count`.
  The selected lane constrains its duration, terminal rates and aggregate.
- `start_position` is where the recorded world's agent stood before its first decision, once per episode. It is
  `null` in a world without places and required everywhere else. The reader checks its rank and number type
  against the arena and that it lies inside, off any wall. Each step holds the `position` after its decision, so the
  start and the steps together say where every decision began. The reader cannot check how far the first decision
  moved, because the pack's own [move function](../config-schemas/movement.md) decides that.
- Every step's `interaction` names the affordance that `resolved`, whether it `completed`, the one
  `interrupted` and the attempt's `elapsed_ticks`. To count a recorded lane's completions, count the
  steps with `completed: true`. They match that lane's
  [training counts](TENSORBOARD_INTEGRATION.md#effort-interruptions-and-completions).
  `elapsed_ticks` is a running total within one attempt, so do not add it up.
  `metadata.affordance_visits` counts successful ticks, not completions. Recordings before format 10
  have that count but no per-step `interaction`. They support effort but no completion or
  interruption total for a `multi_tick` affordance.
- `metadata.substrate` gives the full substrate description. Grid
  coordinates are integers and continuous coordinates preserve binary64
  precision. The served arena must match the recording.
- `metadata.state_names` lists the stored agent variables in declaration
  order, with `metadata.state_bounds` giving each range or `null`.
  Video export draws rank-2 grid recordings, including walls. A bounded
  variable uses a bar. An unbounded variable shows its value.
- Listing, replay and video export refuse earlier formats. Recording
  index schema 9 binds the codec, digest and stored and decoded sizes.
  File size depends on episode length and recorded evidence.

### Database Schema

The SQLite index identifies each recording by run, lane and episode.
The listing includes the following fields.

- run_id, lane, episode_id
- live_transitions, terminal_id, completion_reason
- total_reward and its ledger columns
- curriculum_stage
- recording_reason
- timestamp
- file_path
- file_size_bytes
- compressed_size_bytes

## Troubleshooting

### "Training cannot be followed"

The run writes no feed. Launch training with `--watch-world`. A viewer started on its own also needs `--source-db`.

### "Replay is not available"

The message says why. Either the viewer was built without the run's metrics database (pass
`--source-db`), or the run bound no recording root because it was trained without
`run.envelope.recording`.

### "This run has no recording of episode …"

The run did not record that episode in that world. List the recordings to see what it holds.

### "The recording … could not be verified"

The file may be missing or damaged. Check the server log for the reason, then the path from the
recording index relative to the checkpoint run namespace:

```bash
find "$RECORDINGS_ROOT" -name "episode_*.msgpack*"
```

An unsupported format is refused with its version.

## Performance

- **Decompression**: <10ms per episode load
- **Streaming**: 5-50 steps/sec (configurable)
- **Memory**: ~1-2 MB per loaded episode

---

## Video Export

To save recorded episodes as MP4 files, see the [video export guide](VIDEO_EXPORT_USAGE.md).
