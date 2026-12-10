# Episode Replay System - Usage Guide

## Quick Start

Below, `RUN_ID` is the training run ID and `RECORDINGS_ROOT` is that run's checkpoint namespace
(for example `runs/l1-demo/checkpoints/run-<digest>/`).

### 1. Start Inference Server with Replay Support

Replay mode has no command-line flag. Start the viewer from Python with `run_server`, passing a
database and a recordings directory. The paths below follow the run layout in
[UNIFIED_SERVER_USAGE.md](UNIFIED_SERVER_USAGE.md):

```python
from townlet.demo.live_inference import run_server

run_server(
    "runs/l1-demo/checkpoints",  # checkpoint root (live inference mode)
    port=8766,
    step_delay=0.2,  # 5 steps/sec
    config_dir="configs/default_curriculum",
    level_name="L1_full_observability",
    source_db_path="runs/l1-demo/metrics.db",
    db_path="runs/l1-demo/metrics.db",  # enables replay
    recordings_dir="runs/l1-demo/checkpoints/run-<digest>",  # checkpoint run namespace
)
```

For recordings made during training, `recordings_dir` is the run's checkpoint namespace
(`checkpoints/run-<digest>/`), wherever the recording sink was configured to write.

### 2. Connect Frontend

```bash
cd frontend
npm run dev
# Open http://localhost:5173
```

## WebSocket Protocol

### List Available Recordings

```javascript
// Request
{
  "command": "list_recordings",
  "filters": {
    "stage": 2,              // Optional: filter by curriculum stage
    "reason": "periodic", // Optional: filter by recording reason
    "min_reward": 100.0,      // Optional: minimum reward
    "max_reward": 500.0,      // Optional: maximum reward
    "limit": 50               // Optional: max results (default 100)
  }
}

// Response
{
  "type": "recordings_list",
  "recordings": [
    {
      "episode_id": 100,
      "survival_steps": 50,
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

```javascript
// Request
{
  "command": "load_replay",
  "episode_id": 100
}

// Response
{
  "type": "replay_loaded",
  "episode_id": 100,
  "metadata": {
    "survival_steps": 50,
    "total_reward": 123.4,
    "curriculum_stage": 2,
    "timestamp": 1699123456.78
  },
  "total_steps": 50
}
```

### Playback Controls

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

Protocol 2.0.0 uses the same grid payload in live and replay `state_update`
messages. The `substrate` description is also sent on live `connected` and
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
Live and replay share `step_reward` and `temporal`. Replay's step reward is
the recorded delivered reward. Unrecorded temporal readings and progress
toward an unknown episode cap are `null`. Replay adds `replay_metadata`.

```javascript
{
  "type": "state_update",
  "mode": "replay",
  "schema_version": "2.0.0",
  "episode_id": 100,
  "step": 25,
  "cumulative_reward": 25.0,
  "step_reward": 1.0,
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
    "survival_steps": 50,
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
  episode_id: 100
}));

// Step through manually
ws.send(JSON.stringify({
  command: "step"
}));

// Later, load episode 200 for comparison
ws.send(JSON.stringify({
  command: "load_replay",
  episode_id: 200
}));
```

### Find Problem Episodes

```javascript
// Find low-reward episodes (failures)
ws.send(JSON.stringify({
  command: "list_recordings",
  filters: {
    max_reward: 50.0,  // Failed early
    limit: 20
  }
}));
```

## Implementation Details

### Storage Format

- Recordings contain MessagePack. The default `compression: lz4` writes `episode_{id:06d}.msgpack.lz4`. Set `compression: none` to write raw `episode_{id:06d}.msgpack`.
- Recording format 5 replaces `metadata.grid_extent` with
  `metadata.substrate`, the full description of the recorded level. It
  includes walls and axis order for grids and direction and magnitude bins for
  continuous 2-D movement. Grid coordinates are integers and continuous
  coordinates preserve the runtime's float32 values. `metadata.meter_names`
  follows the compiled meter index. Video export draws rank-2 grid recordings,
  including walls, and labels their bars with those names.
- Listing, replay and video export refuse formats 4 and older. The live server
  replays a recording only when its full substrate description matches the
  served arena. Rank-2 grids are drawn, aspatial recordings show meters without
  a grid, and other spatial recordings stay unrendered.
- Recording readers obtain the codec from the scoped recording index (schema 6)
  and verify the indexed digest and stored and decoded sizes.
- **Size**: ~15-30 KB per episode (compressed)
- **Location**: Recordings directory specified at server startup

### Database Schema

Recordings are indexed in SQLite with:

- episode_id (primary key)
- survival_steps
- total_reward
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

Loading a replay (`load_replay`) pauses live inference and enters replay mode. The
`refresh_checkpoint` command returns the server to live inference: it loads the latest
checkpoint if a newer one exists, otherwise it keeps the installed one. It then unloads the
replay and broadcasts `mode_changed`. Live inference stays paused until a client sends `play`.

```javascript
// Request
{ "command": "refresh_checkpoint" }

// Broadcast (preceded by model_loaded when a newer checkpoint was installed)
{
  "type": "mode_changed",
  "mode": "inference",
  "checkpoint": "checkpoint_ep00005",
  "checkpoint_episode": 500
}
```

The live `connected` message reports the current `mode`.

A command the server cannot accept (an unknown `command`, a missing or empty `command`, invalid
arguments, a frame that is not a JSON object) is answered on the same connection with
`{"type": "error", "command": <the command or null>, "message": ...}`. The connection stays open.

## Troubleshooting

### "Replay not available (no database)"

The server was started without `db_path` and `recordings_dir`. Restart it with both (see Quick Start).

### "Recording not found"

Episode wasn't recorded or database is stale. List recordings to see available episodes:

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

The existing Vue frontend automatically handles replay mode:

- Grid visualization shows walls, agent position, and affordances
- Meters display agent state
- Q-values shown if recorded
- Temporal mechanics (day/night cycle, interaction progress) displayed
- **No code changes needed** - replay uses same state_update format!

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
