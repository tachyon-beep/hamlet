# TensorBoard

Training writes TensorBoard event files alongside the run's metrics database. You don't need to
configure anything; the logger is built into the training loop
(`townlet.training.tensorboard_logger.TensorBoardLogger`, driven by `townlet.demo.runner`).

## Where the logs go

For a run whose metrics database is `<run>/metrics.db`, events are written under
`<run>/tensorboard/<run-digest>/`, where the digest is derived from the run ID. See the run
layout in [UNIFIED_SERVER_USAGE.md](UNIFIED_SERVER_USAGE.md). `scripts/run_demo.py` logs the
exact command at startup:

```text
Training metrics: tensorboard --logdir <run>/tensorboard/<run-digest> --bind_all
```

## Viewing

```bash
uv run tensorboard --logdir runs/l1-demo/tensorboard
# then open http://localhost:6006
```

Point `--logdir` at a parent directory, for example `runs/`, to compare several runs side by side.

## What is logged

| Tag | Meaning |
|---|---|
| `Episode/Survival_Time` | Steps survived in the episode |
| `Episode/Total_Reward` | Delivered reward for the episode |
| `Episode/Extrinsic_Reward`, `Episode/Intrinsic_Reward`, `Episode/Shaping_Reward`, `Episode/Composition_Reward` | The published reward components (see the [drive reference](../config-schemas/drive.md)) |
| `Episode/Intrinsic_Ratio` | Share of the reward that came from the intrinsic term |
| `Curriculum/Stage` | Curriculum stage |
| `Exploration/Epsilon`, `Exploration/Intrinsic_Weight` | Exploration schedule and the effective intrinsic weight |
| `Batch/Vector_Ticks`, `Batch/Live_Agent_Transitions` | Environment steps per batch and the live transitions they produced |
| `Owned/*` | Per-world episode and learner records, including TD error and terminal status |

The tag list is defined in `src/townlet/training/tensorboard_logger.py`; check there for the
current set.
