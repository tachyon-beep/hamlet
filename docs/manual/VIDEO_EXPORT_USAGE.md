# Video Export - Usage Guide

Export recorded episodes to MP4. Set `RUN_ID` to the training run ID and
`RECORDINGS_ROOT` to that run's checkpoint namespace (`checkpoints/run-…/`).
Do not append the current recording output directory. The index resolves paths
from the namespace, including recordings from earlier sink locations.

The run must have recorded. The shipped levels set `recording: null`, so first
[add a recording block](UNIFIED_SERVER_USAGE.md#record-episodes-for-replay-and-video)
and train. For the run in that guide:

```bash
RUN_ID=$(python -c 'import json; print(json.load(open("runs/l1-demo/metrics.db.run.json"))["run_id"])')
RECORDINGS_ROOT=$(ls -d runs/l1-demo/checkpoints/run-*)
```

With `interval: 100` the run records episodes 0, 100, 200 and so on. Export one of those.

## Quick Start

### Export Single Episode

```bash
python -m townlet.recording export 500 \
  --run-id "$RUN_ID" --lane 0 \
  --database runs/l1-demo/metrics.db \
  --recordings "$RECORDINGS_ROOT" \
  --output episode_500.mp4 \
  --fps 60 \
  --dpi 150
```

### Batch Export Multiple Episodes

```bash
python -m townlet.recording batch \
  --run-id "$RUN_ID" --lane 0 \
  --database runs/l1-demo/metrics.db \
  --recordings "$RECORDINGS_ROOT" \
  --output-dir videos/ \
  --stage 2 \
  --min-reward 200.0 \
  --limit 20 \
  --fps 60 \
  --dpi 150 \
  --verbose
```

## Command Reference

### Single Episode Export

```bash
python -m townlet.recording export <episode_id> \
  --run-id "$RUN_ID" --lane 0 \
  --database <db_path> \
  --recordings "$RECORDINGS_ROOT" \
  --output <output.mp4> \
  [--fps 30] \
  [--speed 1.0] \
  [--dpi 100] \
  [--style dark] \
  [--config <pack>] \
  [--verbose]
```

**Arguments**:

- `episode_id`: Episode ID to export (required)
- `--database`: Path to demo database (required)
- `--run-id` and `--lane`: Scope of the indexed recording (both required). A run records one
  world, the one its `run.envelope.recording.lane` declares; asking for another lane refuses and
  names the lanes the run did record.
- `--recordings`: Checkpoint run namespace for DemoRunner recordings (required)
- `--output`: Output MP4 file path (required)
- `--fps`: Frames per second, a positive integer (default: 30)
- `--speed`: Playback speed multiplier, positive and finite (default: 1.0, 2.0 = 2x speed). The encoded
  rate is exactly `fps × speed` (30 × 0.25 encodes at 7.5 FPS); an invalid value is refused before
  anything is rendered.
- `--dpi`: Rendering DPI (100 = 1600×900, 150 = 2400×1350, default: 100)
- `--style`: Visual style - "dark" or "light" (default: dark)
- `--config`: The pack whose declared [presentation](../config-schemas/presentation.md) supplies labels
  and colours. Use the pack that made the run: the export does not check that they match. Without
  this option, or when the pack declares no presentation, colours are neutral and the output says why.
  A pack that does not compile exports nothing.
- `--verbose` / `-v`: Log progress; by default only warnings and errors are logged

Both commands check that `ffmpeg` is installed before reading a recording or rendering a frame.

### Batch Export

```bash
python -m townlet.recording batch \
  --run-id "$RUN_ID" --lane 0 \
  --database <db_path> \
  --recordings "$RECORDINGS_ROOT" \
  --output-dir <output_dir> \
  [--stage <stage>] \
  [--reason <reason>] \
  [--min-reward <min>] \
  [--max-reward <max>] \
  [--limit 100] \
  [--fps 30] \
  [--speed 1.0] \
  [--dpi 100] \
  [--style dark] \
  [--config <pack>] \
  [--verbose]
```

**Filter Arguments**:

- `--stage`: Filter by curriculum stage (e.g., 2)
- `--reason`: Filter by recording reason (e.g., "periodic")
- `--min-reward`: Minimum reward threshold
- `--max-reward`: Maximum reward threshold
- `--limit`: Maximum number of videos to export (default: 100)

**Other Arguments**: Same as single export, plus:

- `--verbose` / `-v`: Enable verbose logging

## YouTube Optimization

### Recommended Settings

**For 1080p uploads (HD)**:

```bash
python -m townlet.recording export 500 \
  --run-id "$RUN_ID" --lane 0 \
  --database runs/l1-demo/metrics.db \
  --recordings "$RECORDINGS_ROOT" \
  --output episode_500.mp4 \
  --dpi 120 \
  --fps 60
```

- Resolution: 1920×1080
- File size: ~10-30 MB per 100 steps
- Quality: Excellent for YouTube

**For 1440p uploads (2K)**:

```bash
python -m townlet.recording export 500 \
  --run-id "$RUN_ID" --lane 0 \
  --database runs/l1-demo/metrics.db \
  --recordings "$RECORDINGS_ROOT" \
  --output episode_500.mp4 \
  --dpi 160 \
  --fps 60
```

- Resolution: 2560×1440
- File size: ~20-50 MB per 100 steps
- Quality: Premium YouTube quality

**For fast prototyping**:

```bash
python -m townlet.recording export 500 \
  --run-id "$RUN_ID" --lane 0 \
  --database runs/l1-demo/metrics.db \
  --recordings "$RECORDINGS_ROOT" \
  --output episode_500.mp4 \
  --dpi 80 \
  --fps 30
```

- Resolution: 1280×720
- File size: ~5-15 MB per 100 steps
- Quality: Good for quick review

### Speed Control

**Slow motion (0.5x)**:

```bash
--speed 0.5 --fps 30
```

- Effective playback: 15 FPS
- Good for detailed analysis

**Normal speed (1.0x)**:

```bash
--speed 1.0 --fps 30
```

- Standard playback

**Fast forward (2.0x)**:

```bash
--speed 2.0 --fps 30
```

- Effective playback: 60 FPS
- Good for long episodes

## Use Cases

### 1. Export All Stage 2 Episodes

```bash
python -m townlet.recording batch \
  --run-id "$RUN_ID" --lane 0 \
  --database runs/l1-demo/metrics.db \
  --recordings "$RECORDINGS_ROOT" \
  --output-dir videos/stage_2/ \
  --stage 2 \
  --limit 50
```

### 2. Export Top Performers

```bash
python -m townlet.recording batch \
  --run-id "$RUN_ID" --lane 0 \
  --database runs/l1-demo/metrics.db \
  --recordings "$RECORDINGS_ROOT" \
  --output-dir videos/top_performers/ \
  --min-reward 300.0 \
  --limit 20
```

### 3. Export Failure Cases

```bash
python -m townlet.recording batch \
  --run-id "$RUN_ID" --lane 0 \
  --database runs/l1-demo/metrics.db \
  --recordings "$RECORDINGS_ROOT" \
  --output-dir videos/failures/ \
  --max-reward 50.0 \
  --limit 20
```

### 4. Export Periodic Recordings

```bash
python -m townlet.recording batch \
  --run-id "$RUN_ID" --lane 0 \
  --database runs/l1-demo/metrics.db \
  --recordings "$RECORDINGS_ROOT" \
  --output-dir videos/checkpoints/ \
  --reason "periodic" \
  --limit 10
```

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

- **Codec**: H.264 (libx264)
- **Pixel format**: yuv420p (YouTube-compatible)
- **CRF**: 18 (high quality, 0=lossless, 23=default, 51=worst)
- **Preset**: slow (better compression)
- **Container**: MP4

### Frame Generation

- **Backend**: matplotlib with Agg (non-interactive)
- **Aspect ratio**: 16:9 (YouTube standard)
- **Color scheme**: Dark theme by default
- **Font**: System default with bold for emphasis

### Performance

- **Rendering**: ~0.1-0.2 seconds per frame
- **Encoding**: ~1-2 seconds per 100 frames (depends on settings)
- **Total time**: ~30-60 seconds for 100-step episode at 1080p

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

Install ffmpeg on your system:

```bash
# Ubuntu/Debian
sudo apt-get install ffmpeg

# macOS
brew install ffmpeg

# Verify installation
ffmpeg -version
```

### "Recording not found"

Episode wasn't recorded. List available recordings:

Start the inference server in replay mode (see [REPLAY_USAGE.md](REPLAY_USAGE.md)), then check
the available episodes in the frontend, or query the database directly.

### Video quality is poor

Increase DPI:

```bash
--dpi 150  # 2400×1350 resolution
```

Or lower the CRF. Edit the `ffmpeg` command in `src/townlet/recording/video_export.py`:

```python
"-crf",
"15",  # Higher quality (lower CRF = better quality)
```

### Export is too slow

Reduce DPI for faster rendering:

```bash
--dpi 80  # 1280×720 resolution
```

Or use a faster preset in the same `ffmpeg` command:

```python
"-preset",
"faster",  # Faster encoding
```

### File sizes too large

Increase CRF (lower quality, smaller files):

```python
"-crf",
"23",  # Default quality (smaller files)
```

Or reduce FPS:

```bash
--fps 24  # Cinematic frame rate (smaller files)
```

## Workflow for YouTube Streaming

### 1. Record Episodes During Training

Declare a recording block in the level’s `run.yaml`. The shipped levels set `recording: null`, which records nothing.

```yaml
run:
  envelope:
    recording:
      output_dir: recordings
      max_queue_size: 1000
      compression: lz4
      criteria:
        periodic:
          interval: 100
      lane: 0  # the world of the batch to record
```

### 2. Batch Export After Training

```bash
python -m townlet.recording batch \
  --run-id "$RUN_ID" --lane 0 \
  --database runs/l1-demo/metrics.db \
  --recordings "$RECORDINGS_ROOT" \
  --output-dir videos/stream_content/ \
  --min-reward 200.0 \
  --limit 50 \
  --dpi 150 \
  --fps 60 \
  --verbose
```

### 3. Upload to YouTube

- Use videos from `videos/stream_content/`
- Set title: "Hamlet DRL Training - Episode {episode_id} - Stage {stage} - Reward {reward}"
- Add description with metrics
- Use tags: "deep reinforcement learning", "AI training", "Hamlet", etc.

### 4. Create Compilation Videos

Combine multiple episodes using ffmpeg:

```bash
# Create file list
for f in videos/stream_content/*.mp4; do
  echo "file '$f'" >> filelist.txt
done

# Concatenate
ffmpeg -f concat -safe 0 -i filelist.txt -c copy compilation.mp4
```

---

**Next Steps**: See `REPLAY_USAGE.md` for real-time replay during training!
