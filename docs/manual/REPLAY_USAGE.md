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
python -m townlet.demo.live_inference \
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
npm run dev
# Open http://127.0.0.1:5173 (the dev server listens on loopback only)
```

The viewer's **Recordings** panel lists the served run's recordings, loads one, steps or plays
it, and returns to live inference with **Exit replay**.

## WebSocket Protocol

### List Available Recordings

The list covers every lane the served run recorded (a run records the world declared by
`run.envelope.recording.lane`; a resumed run may have recorded another), newest episode first.
Each row carries its `run_id` and `lane`.

```javascript
// Request
{
  "command": "list_recordings",
  "filters": {
    "stage": 2,              // Optional: filter by curriculum stage
    "reason": "periodic", // Optional: filter by recording reason
    "min_reward": 100.0,      // Optional: minimum reward
    "max_reward": 500.0,      // Optional: maximum reward
    "limit": 50               // Optional: max results, a positive integer (default 100)
  }
}

// Response
{
  "type": "recordings_list",
  "schema_version": "5.0.0",
  "recordings": [
    {
      "run_id": "run-…",
      "lane": 0,
      "episode_id": 100,
      "live_transitions": 50,
      "total_reward": 123.4,
      "curriculum_stage": 2,
      "recording_reason": "periodic",
      "timestamp": 1699123456.78,
      "file_path": "recordings/run-…/lane-0/episode_000100.msgpack.lz4",
      "file_size_bytes": 8192,
      "compressed_size_bytes": 5432
    },
    // ... more recordings
  ]
}
```

### Load Replay

A recording is selected by run, lane and episode, as a `recordings_list` row names them. All
three are required. The viewer replays only the run it serves; a lane the run never recorded is
refused with a message naming the lanes it did record.

```javascript
// Request
{
  "command": "load_replay",
  "run_id": "run-…",
  "lane": 0,
  "episode_id": 100
}

// Response
{
  "type": "replay_loaded",
  "schema_version": "5.0.0",
  "run_id": "run-…",
  "lane": 0,
  "episode_id": 100,
  "metadata": {
    "live_transitions": 50,
    "total_reward": 123.4,
    "curriculum_stage": 2,
    "timestamp": 1699123456.78
  },
  "total_steps": 50
}
```

### Playback Controls

The frame on screen is the replay's current step. `step` advances one frame and shows it;
`play` advances one frame per step delay. Stepping or playing past the last frame sends
`replay_finished`; `reset` returns to the first frame.

```javascript
// Play
{
  "command": "play"
}

// Pause
{
  "command": "pause"
}

// Single step
{
  "command": "step"
}

// Reset to beginning
{
  "command": "reset"
}

// Seek to specific step
{
  "command": "replay_control",
  "action": "seek",
  "seek_step": 25
}

// Adjust playback speed
{
  "command": "set_speed",
  "speed": 2.0  // 2x speed (10 steps/sec)
}
```

### State Updates

Protocol 5.0.0 uses the same grid payload in live and replay `state_update`
messages. Read `schema_version` on `connected`, recording listings, replay
loads, model loads, state updates and live episode boundaries. The viewer
refuses a stale format before using its data. Live `episode_start`
also reports the simulated worlds, their episode sequences and the
[seeds used for simulation and policy draws](../config-schemas/evaluation.md#pairing-and-isolation).

The `substrate` description is also sent on live `connected` and
`episode_start` messages. It declares `kind` and `rank` plus the geometry
and its rules. Grids carry `sizes`, `boundaries`, `distance_metric`,
`topology`, `diagonals`, and `blocked`. Continuous substrates carry
`bounds`, `boundary`, `distance_metric`, `movement_delta`, and
`interaction_radius`. Aspatial substrates have rank zero and no geometry.

Only rank-2 grids send drawable grid frames. Walls are zero-based `[x, y]`
pairs in `grid.blocked`, with x increasing rightward and y downward. An
open grid sends an empty array. Other substrates send `grid: null`. The
aspatial view still receives meters, affordances, and the last action.

Live `connected` also carries two maps keyed by action index:
`action_labels`, the display labels (a pack may rename any action, INTERACT
included), and `action_names`, the canonical names. The viewer shows labels
and keys engine actions such as INTERACT on the canonical names.
Live `step_reward` and `cumulative_reward` track the selected `reward_metric`.
Replay selects the recorded total. In both modes `reward` and
`cumulative_total_reward` are what the brain received. Read
`reward_inputs` for each term's ID, ledger, eligibility, value, weight
and contribution. Novelty includes its raw reading, runtime scale,
base weight, base-weighted reading and expression weight. A null
`base_weight` means the provider is disabled. `adjustment_reward` is the effect of the authored delivery
expression. `composition_reward` accounts for rounding.

The entry action mask belongs to the decision. The successor mask
belongs to the resulting state, including when the time limit cuts the
episode. `events` carries matching IDs, the selected stop if present,
world, actor and ticks. `measurements` at the final frame reports the
author's [selected readings and aggregate counts](../config-schemas/measures.md).
A run without declarations has no measures. Missing clock and progress
readings use `null`. The viewer gets the selected level’s active period
from `connected.day_length`. It shows the clock at the decision and counts
elapsed ticks through the successor. For example, the seventh frame
starts on tick 6 and ends on tick 7. The excerpt below starts on tick 25.

```javascript
{
  "type": "state_update",
  "mode": "replay",
  "schema_version": "5.0.0",
  "episode_id": 100,
  "step": 25,
  "cumulative_reward": 25.0,
  "step_reward": 1.0,
  "reward_metric": "total",
  "reward": 1.0,
  "cumulative_total_reward": 25.0,
  "extrinsic_reward": 1.0,
  "intrinsic_reward": 0.0,
  "shaping_reward": 0.0,
  "adjustment_reward": 0.0,
  "composition_reward": 0.0,
  "reward_inputs": {
    "terms": [
      {"id": "pay", "ledger": "extrinsic", "fired": true, "value": 2.0, "weight": 0.5, "contribution": 1.0}
    ],
    "subtotal": 1.0,
    "novelty": {"fired": false, "raw": 0.0, "base_weight": null, "base_weighted": 0.0, "scale": 0.0, "weight": 1.0}
  },
  "events": {
    "world_id": "w0", "world_episode_seq": 101, "actor": 0,
    "decision_tick": 25, "tick": 26, "matched": [], "terminal_id": null
  },
  "action_masks": [true, true, true, false, false],
  "successor_action_masks": [true, false, true, true, false],
  "measurements": null,
  "last_action": 2,
  "substrate": {
    "kind": "grid",
    "rank": 2,
    "sizes": [8, 8],
    "boundaries": ["clamp", "clamp"],
    "distance_metric": "manhattan",
    "topology": "square",
    "diagonals": false,
    "blocked": [[3, 0], [3, 2]]
  },
  "grid": {
    "blocked": [[3, 0], [3, 2]],
    "width": 8,
    "height": 8,
    "agents": [
      {
        "id": "agent_0",
        "x": 3,
        "y": 4,
        "color": "blue",
        "last_action": 2
      }
    ],
    "affordances": [
      {"type": "Bed", "x": 2, "y": 3},
      {"type": "Job", "x": 5, "y": 6}
    ]
  },
  "agent_meters": {
    "agent_0": {
      "meters": {
        "energy": 0.8,
        "hygiene": 0.7,
        // ... etc
      }
    }
  },
  "q_values": [0.1, 0.2, 0.3, 0.4, 0.5],
  "temporal": {
    "time_of_day": 12,
    "interaction_progress": 0.5,
    "agent_age": 26,
    "lifetime_progress": null
  },
  "replay_metadata": {
    "total_steps": 50,
    "current_step": 25,
    "live_transitions": 50,
    "total_reward": 123.4,
    "curriculum_stage": 2
  }
}
```

### Replay Finished

```javascript
{
  "type": "replay_finished",
  "episode_id": 100
}
```

## Common Use Cases

### Investigate Specific Episode

```javascript
// 1. List recordings with filters
ws.send(JSON.stringify({
  command: "list_recordings",
  filters: {
    stage: 2,
    min_reward: 200.0
  }
}));

// 2. Load specific episode
ws.send(JSON.stringify({
  command: "load_replay",
  run_id: row.run_id,  // from a recordings_list row
  lane: row.lane,
  episode_id: 500
}));

// 3. Play through slowly
ws.send(JSON.stringify({
  command: "set_speed",
  speed: 0.5  // Half speed
}));

ws.send(JSON.stringify({
  command: "play"
}));
```

### Compare Episodes

```javascript
// Load episode 100
ws.send(JSON.stringify({
  command: "load_replay",
  run_id: row.run_id,  // from a recordings_list row
  lane: row.lane,
  episode_id: 100
}));

// Step through manually
ws.send(JSON.stringify({
  command: "step"
}));

// Later, load episode 200 for comparison
ws.send(JSON.stringify({
  command: "load_replay",
  run_id: row.run_id,  // from a recordings_list row
  lane: row.lane,
  episode_id: 200
}));
```

### Filter by delivered reward

```javascript
// Find episodes at or below the selected threshold
ws.send(JSON.stringify({
  command: "list_recordings",
  filters: {
    max_reward: 50.0,
    limit: 20
  }
}));
```

## Implementation Details

### Storage Format

- Recordings contain MessagePack. The default `compression: lz4` writes `episode_{id:06d}.msgpack.lz4`. Set `compression: none` to write raw `episode_{id:06d}.msgpack`.
- Format 10 stores the world and episode identities, closure reason,
  selected stop, measurements and reward ledger. Every step includes
  the realised reward inputs, interaction, active effects, matched events
  and both the entry and successor action masks. The reader checks terms
  and component totals in their original calculation order. In a measured
  episode, each sample count plus exclusions equals `measurements.world_count`.
  The selected lane constrains its duration, terminal rates and aggregate.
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

### Modes

The inference server supports two modes:

1. **Live Inference Mode** (default): Runs agent on latest checkpoint
2. **Replay Mode**: Streams recorded episodes

Loading a replay (`load_replay`) pauses live inference, lets an open live episode finish, and
enters replay mode. Two commands return the server to live inference. `leave_replay` unloads the
replay. `refresh_checkpoint` also loads the latest checkpoint if a newer one exists, otherwise it
keeps the installed one. Either way the server broadcasts `mode_changed` and resumes playing live
inference. `leave_replay` outside replay mode is an error.

```javascript
// Request
{ "command": "leave_replay" }   // or { "command": "refresh_checkpoint" }

// Broadcast (preceded by model_loaded when a newer checkpoint was installed)
{
  "type": "mode_changed",
  "mode": "inference",
  "checkpoint": "checkpoint_save00005_next00500",
  "checkpoint_episode": 500
}
```

The `checkpoint` field contains the filename stem. In this example,
save 5 resumes at batch episode 500, which is also the value of
`checkpoint_episode`. The live `connected` message reports the current `mode`.

A command the server cannot accept (an unknown `command`, a missing or empty `command`, invalid
arguments, a binary frame, a frame that is not a JSON object) is answered on the same connection with
`{"type": "error", "command": <the command or null>, "message": ...}`. The connection stays open.

## Troubleshooting

### "Replay is not available"

The message says why. Either the viewer was built without the run's metrics database (pass
`--source-db`), or the run bound no recording root because it was trained without
`run.envelope.recording`.

### "Run … recorded no episodes on lane …"

The run recorded other lanes; the message names them. List recordings to see what was recorded:

```javascript
ws.send(JSON.stringify({
  command: "list_recordings",
  filters: {}
}));
```

### "Failed to load episode"

The recording may be missing, corrupted, or stored in an unsupported format. Check the server log for the reason, then verify the path from the recording index relative to the checkpoint run namespace:

```bash
find "$RECORDINGS_ROOT" -name "episode_*.msgpack*"
```

### Playback is choppy

Adjust step delay or speed:

```javascript
ws.send(JSON.stringify({
  command: "set_speed",
  speed: 0.5  // Slower playback
}));
```

## Advanced Features

### Seek to Specific Points

```javascript
// Jump to midpoint
ws.send(JSON.stringify({
  command: "replay_control",
  action: "seek",
  seek_step: 25  // Half of 50 total steps
}));
```

### Query by Recording Reason

The recorder selects episodes by the periodic criterion only, so every recording's reason is
`periodic`:

```javascript
ws.send(JSON.stringify({
  command: "list_recordings",
  filters: {
    reason: "periodic"
  }
}));
```

## Frontend Integration

The Vue frontend's **Recordings** panel drives this protocol: it lists recordings (run, lane,
episode, steps, reward, reason), loads one, steps, plays, pauses or restarts it, and leaves replay.
Replay frames use the live `state_update` format, so the existing grid, meters, Q-values and
temporal displays render them unchanged.

## Performance

- **Server overhead**: Minimal (replay is async I/O)
- **Decompression**: <10ms per episode load
- **Streaming**: 5-50 steps/sec (configurable)
- **Memory**: ~1-2 MB per loaded episode

---

## Video Export

Want to export episodes to MP4 for YouTube or offline viewing? See **VIDEO_EXPORT_USAGE.md** for:

- Command-line video export tool
- Batch export multiple episodes
- YouTube-optimized rendering (1080p/1440p)
- Filtering by stage, reward, reason

**Quick example**:

```bash
# Export single episode
python -m townlet.recording export 500 \
  --run-id "$RUN_ID" --lane 0 \
  --database runs/l1-demo/metrics.db \
  --recordings "$RECORDINGS_ROOT" \
  --output episode_500.mp4 \
  --fps 60 \
  --dpi 150
```

---
