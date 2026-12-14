# Unified server usage

The unified server starts a training thread and a separate live inference process. The viewer loads checkpoints from the selected training run. Start the Vue frontend in a second terminal.

## Start a run

From the repository root, choose a configuration pack, level, WebSocket port and world roster. Each roster entry names one training lane. The example level has eight lanes. Save this declaration as `world-roster.json` and keep it with the run.

```json
{
  "schema": "world-roster-v1",
  "world_ids": ["world-a", "world-b", "world-c", "world-d", "world-e", "world-f", "world-g", "world-h"]
}
```

```bash
uv run python scripts/run_demo.py \
  --config configs/default_curriculum --level L1_full_observability \
  --world-roster world-roster.json --inference-port 8766 \
  --metrics-db runs/l1-demo/metrics.db --checkpoint-dir runs/l1-demo/checkpoints
```

The training configuration supplies the episode budget. Use `--episodes N` to override it. Use `--debug` for detailed logging. When you omit both output arguments, the supervisor creates a timestamped directory using the pack’s configured output subdirectory.

In a second terminal, run `npm run dev` from `frontend/` and open the URL printed by the development server. Use `tensorboard --logdir runs/l1-demo/tensorboard` to inspect training metrics.

## Resume and branch

Before training, the server copies the pack's YAML declarations into `config_snapshot/`
and verifies their content against the compiled pack. It excludes the compiler cache.
If a permitted edit changes the configuration on resume, the server keeps the original
and writes `config_snapshot-<config_hash>/` beside it. A repeated configuration reuses its
verified copy. The training log names the active snapshot. A failed copy or verification
stops launch before a rewind can remove earlier output.

Repeat the launch command with the same metrics database, checkpoint root, roster and configuration to continue from the latest publication. The run declaration beside the database supplies the persistent run ID. Keep the declaration, database, checkpoint files and their SHA-256 sidecars together when moving a run, along with the recording index beside the database when recording is enabled; replay needs it.

The checkpoint filename contains a positive publication sequence. The payload records the next training episode and the save reason. A periodic save and a final save can share an episode boundary while having distinct sequences. The runner selects the greatest numeric sequence inside the selected run, checks its digest and validates its source and boundary before restoring the learner for a fresh episode. To go back to an earlier publication instead, add `--rewind-to-sequence N`: the runner resumes from sequence N and discards every later checkpoint, metrics row, recording and TensorBoard event. `training.log` keeps every launch.

## Find the artifacts

For the command above, the run directory contains these paths. The directory suffix under `checkpoints/` and `tensorboard/` is the SHA-256 digest of the run ID.

```text
runs/l1-demo/
├── metrics.db
├── metrics.db.run.json
├── training.log
├── config_snapshot/
├── checkpoints/
│   └── run-<digest>/
│       ├── checkpoint_ep00001.pt
│       └── checkpoint_ep00001.pt.sha256
└── tensorboard/
    └── run-<digest>/
        └── events.out.tfevents...
```

When recording is enabled, the recorder writes to `checkpoints/run-<digest>/<output_dir>/run-<digest>/lane-0/`, where `<output_dir>` is the run’s `recording.output_dir`, and indexes the recordings in `metrics.db.recordings.sqlite3` beside the database. Each writer lock sits at its normal path when its directory already exists. Otherwise it is a hidden `.townlet-<hash>.lock` in the nearest existing parent directory, and it stays there for the run. Locks hold only the writer’s PID. If the viewer reports no checkpoints, check the selected metrics database and checkpoint root and confirm that training has published a file with its sidecar. If the WebSocket port is occupied, choose an available port with `--inference-port` and point the frontend at that port. Press Ctrl+C in the supervisor terminal to request shutdown.

## Security

The inference server has no authentication. It listens on loopback (`127.0.0.1`) unless you pass
`--inference-host`, and the frontend dev server also binds loopback only. Widen the host only on a
trusted network. See [SECURITY.md](../../SECURITY.md).
