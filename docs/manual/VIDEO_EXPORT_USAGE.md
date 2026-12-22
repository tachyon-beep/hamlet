# Video Export - Usage Guide

Export recorded episodes to MP4. Set `RUN_ID` to the training run ID and
`RECORDINGS_ROOT` to that run's checkpoint namespace (`checkpoints/run-…/`).
Do not append the current recording output directory. The index resolves paths
from the namespace, including recordings from earlier sink locations.

The run must have recorded. The shipped levels set `recording: null`, so first
[add a recording block](UNIFIED_SERVER_USAGE.md#record-episodes-for-replay-and-video)
and train. For the run in that guide:

```bash
RUN_ID=$(uv run python -c 'import json; print(json.load(open("runs/l1-demo/metrics.db.run.json"))["run_id"])')
RECORDINGS_ROOT=$(ls -d runs/l1-demo/checkpoints/run-*)
```

With `interval: 100` the run records episodes 0, 100, 200 and so on. Export one of those.

## Quick Start

You need the `ffmpeg` program. See [requirements](#requirements).

### Export Single Episode

```bash
uv run python -m townlet.recording export 500 \
  --run-id "$RUN_ID" --lane 0 \
  --database runs/l1-demo/metrics.db \
  --recordings "$RECORDINGS_ROOT" \
  --output episode_500.mp4 \
  --config configs/default_curriculum
```

### Batch Export Multiple Episodes

```bash
uv run python -m townlet.recording batch \
  --run-id "$RUN_ID" --lane 0 \
  --database runs/l1-demo/metrics.db \
  --recordings "$RECORDINGS_ROOT" \
  --output-dir videos/ \
  --min-reward 200.0 \
  --limit 20 \
  --config configs/default_curriculum
```

This writes one file for each matching episode, for example `videos/episode_000500.mp4`.
If you trained on a copy of the pack, name the copy in `--config`.

## Command Reference

Both commands need these options.

| Option | Meaning |
| --- | --- |
| `--run-id` and `--lane` | The run and the recorded world. A run records one world, the one its `run.envelope.recording.lane` declares. Asking for another lane refuses and names the lanes the run did record. |
| `--database` | The run's metrics database. |
| `--recordings` | The run's checkpoint namespace, `RECORDINGS_ROOT` above. |

`export` also needs the episode ID as its first argument and `--output`, the MP4 file to write.
`batch` also needs `--output-dir`, the folder to write to.

Both commands accept these options.

| Option | Default | Meaning |
| --- | --- | --- |
| `--fps` | 30 | Frames per second, a positive integer. Each recorded step is one frame. |
| `--speed` | 1.0 | Playback speed, positive and finite. 0.5 is half speed and 2.0 is double. The encoded rate is exactly `fps × speed`, so 30 × 0.25 encodes at 7.5 FPS. An invalid value is refused before anything is rendered. |
| `--dpi` | 100 | Picture size: 80 is 1280×720, 100 is 1600×900, 120 is 1920×1080, 150 is 2400×1350 and 160 is 2560×1440. |
| `--style` | `dark` | `dark` or `light`. |
| `--config` | none | The pack whose declared [presentation](../config-schemas/presentation.md) supplies labels and colours. Use the pack that made the run: the export does not check that they match. Without this option, or when the pack declares no presentation, colours are neutral and the output says why. A pack that does not compile exports nothing. |
| `--verbose`, `-v` | off | Log progress. By default only warnings and errors are logged. |

`batch` also accepts these filters.

| Option | Default | Meaning |
| --- | --- | --- |
| `--stage` | all | Only episodes recorded at this [practice](../config-schemas/practice.md) stage, counted from 0. A level that declares no practice records every episode at stage 0. |
| `--reason` | all | Only episodes recorded for this reason. `periodic` is the only reason at present. |
| `--min-reward`, `--max-reward` | none | Only episodes whose delivered reward is within these limits. |
| `--limit` | 100 | The most videos to export, newest episodes first. |

Both commands check that `ffmpeg` is installed before reading a recording or rendering a frame.

## Video Features

The exported videos include:

### Grid View (Left Panel)

- The recorded rectangular grid with its walls. Only two-dimensional grids can be exported.
- Each affordance, marked with the first three letters of its label. The label and colour come from
  the pack named by `--config`. Without a declared colour every affordance has the same neutral
  colour, whatever it is called.
- The agent's recorded position

### Meters Panel (Top Centre)

- One row for each recorded agent value, in recorded order, with its value
- A bar across the declared range. A value with no bounds is shown as a number only.
- The declared label and colour from `--config`, or the variable's name in one neutral colour

### Info Panel (Top Right)

- Episode ID and curriculum stage
- Decision tick and the index of the chosen action
- Reward delivered on this tick
- The offer the choice resolved to, how many ticks it has run and whether it completed, and any
  interaction that was interrupted
- Clock phase and interaction progress, where recorded
- Apart from those, the whole episode's length and delivered reward

### Q-Values Panel (Bottom Right)

- Bar chart of the Q-values at the decision, by action index
- The chosen action in green
- Hatched bars for actions that were not legal
- Value labels on bars

## Technical Details

### Video Format

- **Codec**: H.264 (libx264) in an MP4 file
- **Pixel format**: yuv420p, which most players and video sites accept
- **Quality**: CRF 18 with the `slow` preset. On this scale 0 is lossless and 51 is worst.
- **Aspect ratio**: 16:9

### Performance

Drawing the frames takes most of the time, and larger pictures take longer. On four threads of a
busy CPU, a 39-step episode took 18 seconds to export at 1920×1080 and made a 0.2 MB file.

### Requirements

- **ffmpeg**: Must be installed on system

  ```bash
  # Ubuntu/Debian
  sudo apt-get install ffmpeg

  # macOS
  brew install ffmpeg
  ```

- **Python packages**: matplotlib and pillow, from the `recording` extra. `uv sync --all-extras --locked` installs it.

## Troubleshooting

### "ffmpeg not found"

[Install ffmpeg](#requirements), then check it with `ffmpeg -version`.

### "Recording not found"

The run did not record that episode. With `interval: 100` it records episodes 0, 100, 200 and so on.
To see what a run holds, open it in the viewer's **Recordings** panel (see the
[replay guide](REPLAY_USAGE.md)), or export with `batch`.

### Video quality is poor

Raise `--dpi`, for example to 150.

### Export is too slow

Lower `--dpi`, for example to 80.

### File sizes too large

Lower `--dpi`, or compress the finished file again. A higher CRF gives a smaller file and a poorer picture.

```bash
ffmpeg -i episode_500.mp4 -crf 28 episode_500_small.mp4
```
