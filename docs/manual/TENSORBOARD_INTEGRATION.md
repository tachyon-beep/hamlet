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
Training metrics: uv run tensorboard --logdir <run>/tensorboard/<run-digest>
```

## Viewing

```bash
uv run tensorboard --logdir runs/l1-demo/tensorboard
# then open http://localhost:6006
```

Point `--logdir` at a parent directory, for example `runs/`, to compare several runs side by side.

TensorBoard listens only on your own machine. If you train on another computer, add `--bind_all`
to open the page from elsewhere on the network. TensorBoard has no login, so anyone who can reach
the port can read the run. Use `--bind_all` only on a network you trust.

## What is logged

### Per lane, per batch episode

| Tag | Meaning |
|---|---|
| `<agent>/Episode/Live_Transitions` | Steps taken including the final action |
| `<agent>/Episode/Terminal` | Selected terminal ID, only for an authored stop |
| `<agent>/Episode/Completion_Reason` | Closure reason for the recorded lane |
| `Measures/<name>` | Numeric result of a [declared measure](../config-schemas/measures.md). Read the sample count and exclusions in `Owned/Batch`. |
| `<agent>/Episode/Total_Reward` | Delivered reward for the episode |
| `<agent>/Episode/Extrinsic_Reward`, `Intrinsic_Reward`, `Shaping_Reward`, `Adjustment_Reward`, `Composition_Reward` | The published reward components (see the [drive reference](../config-schemas/drive.md)) |
| `<agent>/Episode/Intrinsic_Ratio` | Share of the reward that came from the intrinsic term |
| `<agent>/Episode/Normalised_Score_Entropy` | How evenly the Q-values are spread at the lane's last eligible step: the entropy of their softmax over every action, divided by its maximum. It ignores legality and exploration, so it [does not say how sure the choice was](../architecture/RUNTIME.md#9-telemetry-metrics-and-recording). |
| `<agent>/Curriculum/Stage` | Curriculum stage |
| `<agent>/Exploration/Epsilon`, `<agent>/Exploration/Intrinsic_Weight` | Exploration schedule and the effective intrinsic weight |
| `<agent>/Affordances/<name>` | Effort: successful interaction ticks at the affordance. Absent if there were none. |
| `<agent>/Interruptions/<name>`, `<agent>/Completions/<name>` | Attempts that stopped unfinished, and interactions that finished. Written with a zero where the affordance was used, and absent where it was not. |
| `<agent>/CustomActions/<name>` | Times the lane chose the custom action |
| `Batch/Vector_Ticks`, `Batch/Live_Agent_Transitions` | Environment steps per batch and the live transitions they produced |
| `Owned/*` | Per-world episode and learner records, including TD error and terminal status |

A run made with 0.3.0 has the score entropy under `<agent>/Episode/Policy_Entropy`. The values mean the same.

### Effort, interruptions and completions

The trainer counts these three from each resolved decision, separately for every world and
affordance. Two attempts of two ticks each at a three-tick job, both abandoned, are four ticks, two
interruptions and no completion. One decision can interrupt one affordance and complete another. An
attempt still open when the episode ends is neither. The counts do not depend on recording.

The console summary prints them for lane 0, whose world it names:

```text
Affordances:    world w0 | Job: 7 ticks, 2 interrupted, 1 completed
```

The metrics database's `affordance_visits` table answers a different question. It holds, for lane 0
only, how often one successful interaction tick followed another, a repeat at the same affordance
included.

Older output has no completion evidence for affordances that take several ticks:

- An event file without `Completions/*` still gives effort through `Affordances/*`.
- An older console summary printed `Job: 4 (1)`. The first number is effort. The number in brackets
  is that effort divided by the duration, which counts abandoned work as completed. Ignore it.
- For an `instant` affordance every successful tick is a completion, so its effort is its completion
  count.
- For a `multi_tick` affordance, effort divided by the duration and rounded down is only an upper
  bound on completions. The record cannot give the exact completions or any interruptions.

### BAC telemetry, one value per batch episode

Every value below is an aggregate over the batch (never per lane), accumulated on the device
during the episode and read once when the episode is published. A family appears only when it
has something to report: no learner update means no `Learner/*` or `Brain/*` point.

The x-axis differs by family:

- `Learner/*` and `Brain/*` (except `Brain/LSTM/*`): the cumulative optimizer-update count.
- `Curiosity/Predictor_*` and `Curiosity/ICM/*`: the cumulative predictor-minibatch count.
- Everything else: the batch episode.

| Tag | Meaning |
|---|---|
| `Learner/Updates_Count`, `Target_Syncs_Count` | Optimizer updates and target-network copies in the episode |
| `Learner/Loss_Mean` | Mean over the episode's updates of the learner loss |
| `Learner/TD_Abs_Mean`, `TD_Abs_Max` | Mean absolute TD residual, and the largest one |
| `Learner/Q_Mean`, `Q_Abs_Max`, `Target_Mean` | Predicted Q (mean, largest magnitude) and the TD target mean |
| `Learner/Grad_Norm_Mean`, `Grad_Norm_Max` | Total gradient norm before clipping |
| `Learner/Clip_Frac` | Share of updates whose pre-clip norm exceeded `learner.update.max_grad_norm` |
| `Learner/Learning_Rate` | The learning rate after the episode's last scheduler step |
| `Brain/Grad_Norm/<group>_Mean` | Pre-clip gradient norm per parameter group: `Encoder`, `Memory`, `Head`, and finer groups (`Encoder/<token type>`, `Encoder/Aggregator`, `Head/Value`, `Head/Advantage`) |
| `Brain/Weight_Norm/<group>` | Parameter norm per group after the episode's last update |
| `Brain/Dueling/Value_Mean`, `Advantage_Spread_Mean` | Dueling head only: the value stream, and the mean absolute centred advantage |
| `Brain/Token/Pooled_Norm`, `Online_Target_Cosine`, `Presence_Flips_Mean` | Token-set encoder only, on the episode's last learner batch |
| `Brain/LSTM/Hidden_Norm_At_Reset_Mean` | Recurrent brains: rollout memory norm when a lane resets |
| `Replay/Size`, `Occupancy`, `Eligible`, `Sampleable`, `Ready`, `Episodes` | The replay at the episode's last training tick. `Eligible` counts the transitions that the practice plan's `eligible` rule admits |
| `Replay/Beta`, `Max_Priority`, `Priority_Mean` | Prioritized replay state |
| `Replay/Weight_Mean`, `Weight_Min`, `Sampled_Draw_Ratio_Mean` | Prioritized replay: importance weights, and draw probability relative to a uniform draw |
| `Drive/Extrinsic/<term id>`, `Drive/Shaping/<term id>` | Each authored term's episode sum, averaged over the lanes that took a step |
| `Drive/Fire_Rate/<term id>` | Step terms: share of eligible steps where `when` held; terminal terms: share of lanes it paid |
| `Drive/Potential/<term id>_Mean` | Mean Φ over eligible steps |
| `Drive/Intrinsic/Weight_Mean` | Mean of the authored intrinsic `weight` over eligible steps |
| `Curiosity/Novelty_Mean` | Mean raw provider novelty over eligible steps |
| `Curiosity/Predictor_Updates_Count`, `Predictor_Overflow_Count` | Predictor minibatches, and those forced by a full pending buffer |
| `Curiosity/Predictor_Loss_Mean` | Mean predictor loss over the updates this process ran |
| `Curiosity/ICM/Inverse_Loss_Mean`, `Forward_Loss_Mean` | ICM only: the unweighted parts of its objective |
| `Curiosity/RND/Novelty_RMS` | RND normalizer (root mean square of novelty) |
| `Curiosity/Adaptive/Gate_Open_Frac`, `Window_Fill_Frac`, `Measure_Mean`, `Measure_Variance_Mean` | Adaptive RND annealing gate on the committed directed measure samples |
| `Curiosity/Count/Table_Size`, `Evictions_Count` | Count-based provider table |

Under `per_world` curiosity the `Curiosity/RND`, `Adaptive` and `Count` readings are means over
the worlds' providers.

TensorBoard is the only sink for these values. The tag list is defined in
`src/townlet/training/telemetry.py` and `src/townlet/training/tensorboard_logger.py`.
