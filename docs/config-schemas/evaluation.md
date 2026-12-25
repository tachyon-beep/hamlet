# Held-out policy evaluation

The experiment declares one ordered list of evaluation worlds at pack scope.
Every level also needs an `evaluation` protocol, either shared by the pack or
replaced in full at the level. The two declarations can share one file as in
[default_curriculum](../../configs/default_curriculum/evaluation.yaml).

```yaml
evaluation_worlds:
  world_ids: [eval0, eval1]

evaluation:
  baselines:
    random: {kind: uniform_legal}
    wait: {kind: constant, action: WAIT}
  seed: 1042
  epsilon: 0.01
  policy_mode: greedy_eval
  reward_metric: extrinsic
  curiosity_initialization: fresh
  curiosity_update_policy: reward_statistics_only
```

Every field is required. Use `baselines: {}` to offer only the checkpoint.
Baseline names begin with an ASCII letter or underscore and may also contain digits.
Each world ID must be a distinct nonempty string without leading or trailing
whitespace. The compiler refuses an empty list, overlap with **any** level's
[training roster](run.md) and an evaluation seed equal to that level's
`run.identity.seed`. Evaluation seeds, including overrides, must be integers
from 0 through `2**64 - 1`. Check both rosters and the effective baselines with
`uv run python -m townlet.universe inspect PACK --level LEVEL --format json`.

## Running a policy

Use the same published checkpoint as the reference for each policy. For example,
set `CHECKPOINT` to a checkpoint file from `L0_0_minimal`, then run these commands
from the repository root.

```bash
evaluate=(uv run scripts/evaluate_policy.py --config configs/default_curriculum
          --level L0_0_minimal --checkpoint "$CHECKPOINT" --episodes 2)
"${evaluate[@]}" --output trained.json
"${evaluate[@]}" --baseline random --output random.json
"${evaluate[@]}" --baseline wait --output wait.json
```

The command [reads the checkpoint as data](../../SECURITY.md#trust-boundaries) and runs
no code from it. The checkpoint digest in a report identifies the file. It does
not show who made it.

The CLI can replace an existing report. It refuses checkpoint or digest paths
and aliases of any publication in the source checkpoint directory. In that
directory it also protects `writer.lock` and the `.checkpoint-*` staging
directories, including files within them.

- Without `--baseline` the evaluator uses the checkpoint network in
  `greedy_eval` (inference mode) or `mc_dropout` (dropout active), with
  `epsilon` between 0 and 1. A report's `degraded` lists any bindings the brain
  cannot supply. The CLI also writes those lines to stderr.
- `uniform_legal` samples uniformly from the current legal actions in each
  active world. The draw belongs to that world's ID, episode and decision.
- `constant` takes one enabled action by canonical name. The compiler checks
  that name on every level using the protocol. If a dynamic mask blocks it,
  evaluation stops with the affected worlds and tick. No fallback is chosen.

A baseline bypasses network decisions. It refuses `--epsilon` and
`--policy-mode`. The checkpoint reference still supplies the verified source
identity and any requested curiosity snapshot. Every policy uses the same
observations, masks, reward program, terminal rules and declared measures.
Choose `extrinsic`, `intrinsic`, `shaping` or `total` for `reward_metric`.
The CLI accepts `--reward-metric`, `--seed` and `--episode-cap` overrides.
`--seed` is the evaluation seed. The training seed comes from the checkpoint, so
a run trained with [`run_demo.py --run-seed`](run.md#which-tools-are-told-the-seed)
is evaluated against the same pack with no extra flag.
The cap otherwise comes from `level.episode.time_limit`.

A level that declares [practice](practice.md) needs `--practice-stage NAME`. The
evaluator refuses a missing name, an unknown name and a name on a level without a plan.

`--candidate` plays the model that training results [selected](candidate.md#play-the-candidate)
instead of the learner that the run resumes. It refuses a checkpoint that holds none, and
cannot be combined with `--baseline`. Playing a candidate writes nothing to the run.

## Pairing and isolation

The evaluator validates the publication against its original training roster,
then starts fresh worlds at episode sequence 1. The `next` number in a
[checkpoint name](run.md#checkpoints-and-recordings) belongs to training.
It never selects an evaluation episode. Persistent variables start at
their declared initial values and carry across episodes within this invocation.
The evaluation seed controls world draws, independently of training seed, width
and episode history. Match world ID and episode sequence across policies with
the same evaluation seed, physical declarations and episode cap. A live viewer
continues to project the checkpoint's actual training worlds.

With `mc_dropout`, each successful request for a decision in a live world
gets a fresh sample, even on the same observation and tick. Masks depend on
the evaluation seed, world ID, episode sequence, that world's selection
count and the layer, recurrent boundary and feature. Paused or completed
worlds, rejected selections and inspection consume no samples. Greedy
evaluation disables dropout. Training updates retain their own random state.

Exploration still draws once per decision tick. Both exploration and
simulation use the evaluation seed for held-out episodes and the checkpoint's
training seed for live projection. Changing the viewer's seed can therefore
change dropout without changing the projected worlds. The network processes
rows in a stable world order and returns them in the declared order. Compare
exact values on the same device and execution setup.

Curiosity starts `fresh` or from a `source_snapshot`. A snapshot requires the
training device.
A shared snapshot copies the shared provider. For a per-world snapshot pass
one training ID per evaluation world in declaration order, for example
`--curiosity-source-world-ids w1 w0`. Repeated IDs produce independent copies.
The update policy is `read_only`, `reward_statistics_only` or `local_learning`.
Updates stay in the evaluation session. A fresh provider starts at
`initial_weight`. A snapshot copies the provider's current weight and learned
state. Evaluation never advances the adaptive annealing window. The report
records the effective behavior and the selected sources. The Python entry point
`townlet.demo.policy_evaluation.evaluate_policy` accepts `baseline="random"`
and the `curiosity_source_world_ids` override. Run concurrent training and
evaluation in separate processes.

## Report identity

The report and the viewer's `episode_start` message record `randomness`.
`simulation_seed` covers world commands and exploration. `dropout_seed`
identifies the policy seed for Monte Carlo dropout. `command_domain`,
`selection_domain` and `dropout_domain` identify the sampling schemes.
Constant actions have no selection domain. Policies without Monte Carlo
dropout have no dropout domain or seed. Those fields are null.

`evaluation_worlds_hash` identifies the ordered experiment roster.
`evaluation_hash` identifies the authored protocol. Editing these declarations
leaves checkpoint resume compatibility intact. The report records the
effective `evaluation_identity`, the overrides, both seeds and the source
checkpoint digest. `run.world_ids` are the measured worlds and
`run.training_world_ids` identify the source roster. `run.world_identity`
binds the evaluation seed and roster to the physical level independently of
the reward terms. `reward_identity`
records the drive and the learner settings that affect payout, including
curiosity and any discount used by potential shaping. It contributes to
`evaluation_identity`. Changing only the training target transform preserves
these evaluation identities. The training clock selects progress separately
from the physical world.

Both `reward_identity` and `evaluation_identity` identify configuration.
Different learned snapshots can have identical configuration hashes and pay
different bonuses. To compare bonuses or total rewards under `source_snapshot`,
also match `policy.checkpoint.sha256` and the source-world mapping.

`execution_profile` is the [execution profile](../architecture/RUNTIME.md#81-what-is-promised)
of the evaluation itself. `policy.checkpoint.execution_profiles` lists the profiles that the
checkpoint was trained under, with the first batch episode of each. They are records. Neither
enters an identity hash, and a difference refuses nothing.

`policy.baseline`
names the selected declaration or is null for a checkpoint policy. Baselines
report null network fields and epsilon. Per-world `action_counts` count only
live decisions, including the final transition.

The `training` record describes the exact checkpoint, even if training has
since advanced. Inspect `lifetime.optimizer_updates`, `budget_cuts`,
`interruptions` and `diagnosis` alongside [the launch counters](run.md).
A short training run can produce a policy with zero updates. Playing it
repeatedly does not train it. `policy.parameter_digest` identifies the
online weights. For a baseline this field is null and the training record
describes its reference checkpoint.

For [comparisons](comparison.md), `comparison_contract` identifies the
published inputs, physical declarations, execution limits and external sources.
Its `policy_contract` identifies the observation, the actions and the network that
give saved parameters their meaning.
Each entry of `sources` gives the draw's `site`, its `reading` (`variable`,
`availability`, `spawn`, `placement` or `items`), the `name` that is read and its
`timing`: before every `decision`, before the first of each `episode`, or before
the first of the `first_episode` only. `play_draws` says which draws play can
change and how. `pay_draws` lists the draws in the reward. See
[which random values must match](comparison.md#which-random-values-must-match).
`input_digests` associate source readings at each live decision with their
seed, world, episode, site and tick. These are operator records. Keep
reports with the experiment, especially when a private variable has few
possible values and its digest would be easy to reproduce.

`practice_stage` names the [practice stage](practice.md) that was played. It is null on
a level without a plan. `comparison_contract.practice` adds the stage's settings, and
`evaluation_identity` binds both. The plan's other rules decide only what training
plays next, so `run.world_identity` leaves them out.

`policy.candidate` is null unless a candidate played. It then gives the batch and practice stage
that earned its score, the `score`, `samples` and `measure`, the learner's `optimizer_updates` at
that batch and the `rule_hash`. Its `evidence` is `in_sample`, because the score comes from
training. `policy.parameter_digest` identifies the weights that played. The `training` record and
`policy.checkpoint` still describe the save and its latest learner, and a `source_snapshot` of
curiosity comes from that learner. `evaluation_identity` binds the rule, so a candidate and the
learner never share one.

## Episode results

In `policy-evaluation-v16`, each entry in `worlds` covers one episode for one
world. `live_transitions` counts its decisions, including the final step.
`events` identifies the matched conditions and selected stop with the
actor, world, episode sequence and timing. A match can occur without
ending the world. The authored stop order resolves simultaneous stops.

| Ending | `completion_reason` | `terminal_id` |
| --- | --- | --- |
| An authored stop, including on the last permitted step | `authored_terminal` | Selected stop ID |
| Time limit without an authored stop | `cap` | `null` |

`summary` counts world episodes and averages live transitions and rewards.
Use an authored measure to judge a result. For example, an author can
count a cap as a sample, exclude it, or measure elapsed decisions regardless
of the ending. The learner uses the level's selected progress measure.
An external budget cut during training leaves the unfinished world unscored.
On shutdown the runner discards the open batch and keeps the previous
committed result for recovery.

## Declared measures

When the selected level has a [measures declaration](measures.md), evaluation
records its `measures_hash` and `measure_declarations` alongside the evaluation
settings. Changing a reporting-only measure changes its hash independently
of the evaluation protocol and checkpoint identity. A measure selected by
`level.progress_measure` also affects training and gates resume.

Each `worlds[]` entry includes `measures` keyed by name. The declaration's
`select` expression determines eligibility and `perspective` labels whose
interests the reading represents. An excluded world has a null value. The
matching `episode_measures[]` entry has the same `episode` number and a
`measures` mapping of `{value, samples, excluded}` across those worlds.
Evaluation numbers episodes from one. Check `samples` before using a value.
An empty aggregate can have a declared display value but no observations.

With no declaration the measure fields are absent. An explicit
`measures: {}` produces empty mappings and its own hash.
