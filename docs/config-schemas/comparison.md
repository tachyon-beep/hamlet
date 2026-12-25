# Compare two policies

Choose one [declared measure](measures.md) and two policies. A policy is the
latest learner of a published checkpoint, its [candidate](candidate.md) or a
declared [baseline](evaluation.md#running-a-policy).
[compare_runs.py](../../scripts/compare_runs.py) scores each one from
the start of the same [held-out worlds](evaluation.md#pairing-and-isolation).
It prints one JSON report to standard output. Input errors go to standard
error and exit with status 2.

## Try the dispatch experiment

A dispatcher can ship one parcel or sort four before pickup. Both policies
are judged by the fraction of episodes in which a parcel shipped. The only
difference among the training settings that gate resume is the reward.

| Pack | Reward for SHIP | Reward for SORT | What the learner earns |
| --- | ---: | ---: | --- |
| [Dispatch A](../../configs/reference/dispatch_a/drive.yaml) | 1 | 0 | Parcels shipped |
| [Dispatch B](../../configs/reference/dispatch_b/drive.yaml) | 1 | 4 | Parcels handled |

Run these commands from the repository root in a Bash shell. Each training
worker uses four worlds, seed 42 and 32 one-step episodes. The worker records
the exact checkpoint it published in `train_summary.json`.

```bash
study=$(mktemp -d)
for side in a b
do
  CUDA_VISIBLE_DEVICES='' PYTHONPATH=src uv run python scripts/learning_check/train_worker.py \
    --pack "configs/reference/dispatch_$side" --level L0 \
    --episodes 32 --out "$study/$side"
done

read_dispatch_checkpoint() {
  uv run python -c 'import json, sys; print(json.load(sys.stdin)["final_checkpoint"])' < "$study/$1/train_summary.json"
}

CUDA_VISIBLE_DEVICES='' uv run python scripts/compare_runs.py \
  --a configs/reference/dispatch_a L0 "$(read_dispatch_checkpoint a)" --a-policy latest \
  --b configs/reference/dispatch_b L0 "$(read_dispatch_checkpoint b)" --b-policy latest \
  --measure dispatch_rate --episodes 2
```

In the [CPU regression test](../../tests/test_townlet/integration/test_run_comparison.py),
A ships and B sorts on each of the four observations per side. This gives A a
`dispatch_rate` of 1, B a rate of 0 and a difference of +1. The held-out
worlds are `eval0` and `eval1` with seed 1042. The decision is deterministic
in this example. Repeating it checks the protocol. It provides no estimate
of how much the result varies across training seeds.

To ask whether training helped at all, play the same checkpoint against
a baseline. This one always sorts, so the difference is again +1.

```bash
CUDA_VISIBLE_DEVICES='' uv run python scripts/compare_runs.py \
  --a configs/reference/dispatch_a L0 "$(read_dispatch_checkpoint a)" --a-policy latest \
  --b configs/reference/dispatch_a L0 "$(read_dispatch_checkpoint a)" --b-policy baseline:sort \
  --measure dispatch_rate --episodes 2
```

## Choose what each side plays

`--a-policy` and `--b-policy` are required. Neither has a default, because
the choice decides what the result means.

| Policy | What plays |
| --- | --- |
| `latest` | The learner in the checkpoint, which a run would resume |
| `candidate` | The model in the checkpoint that [training results selected](candidate.md) |
| `baseline:NAME` | An entry of `evaluation.baselines` on that side's level. The checkpoint is only its [reference](evaluation.md#running-a-policy) |

Both sides can use one checkpoint. Its latest learner against its candidate
asks whether later training helped. A learner against a baseline asks whether
it beats a fixed rule.

- A candidate that the checkpoint does not hold is an input error that names
  the checkpoint. The learner never plays in its place.
- A candidate's own score comes from training. The report labels it `in_sample`
  under `policy.candidate`. The scores in the comparison are held out.
- Two sides that play the same policy are refused. Saved models are the same when
  their parameters, their network and what they observe and choose from are
  equal. The file, the run and the reward do not matter. Baselines are the same
  when their rules are equal, whatever their names.
- The policy on one side changes nothing for the other. Each side starts its
  own fresh worlds from the same seed.

## Use your own runs

Each of `--a` and `--b` takes a pack directory, a level name and a
[checkpoint file](run.md#checkpoints-and-recordings). Keep each digest
beside its checkpoint. The command [reads both files as data](../../SECURITY.md#trust-boundaries).
A digest does not show who made a file. Each side must
pass admission against its own experiment and information rights.
Comparing runs grants no serving, resume or transfer permission.

`--episodes` sets the number of repeats per evaluation world. Both runs
must agree on level name, physical rules, [execution limits](effects.md#execution-limits),
stops, vision, ordered evaluation IDs, cap and evaluation protocol. This includes seed, epsilon, policy mode,
curiosity settings, reward metric and declared baselines. When a side is a
baseline, the epsilon, policy mode and selection draws that played may differ.
The two levels must still declare the same evaluation protocol. For per-world
`source_snapshot` curiosity, supply `--curiosity-source-world-ids` with one
training ID per held-out world in order. The mapping applies to both runs.

When the levels declare [practice](practice.md), pass `--practice-stage` with the
stage both sides play. Two results pair only when the stage name and its
settings match, because a different stage is a different task. The plans can
differ. To compare a plan with fixed practice, give the fixed pack a plan with
that one stage and `transitions: []`.

`--measure` selects the same declaration on both sides, including eligibility,
perspective, aggregation, empty value and direction. Other reporting
measures can differ. The default `--treatment reward` compares the same
held-out problem. It also allows different training seeds, training rosters,
brains and learners. Check `family_differences` before attributing a change
to any single factor.

## Compare what a policy sees

For an information comparison, keep the physical state including all
variables and read and write rights identical. Change only `exposed_to`
and the semantic type and normalisation required by that publication.
Keep the reward, brain, learner, training seed, declared training horizon
and requested limits fixed. Select saves with the same number of completed
batch episodes. Previous budget cuts must match in order, batch episode
and requested budget. The comparison checks their `budget_cut_digest` even
after later launches. One policy may end worlds earlier, so its live
transition and optimiser update counts can differ. Play the latest learner on
both sides, or a candidate on both that the same rule chose at the same batch.
A baseline observes nothing, so it never pairs here.

For example, make two copies of [Transaction alerts](../../examples/transaction-alerts/).
In **both** copies add this member just after `amount` in `world.yaml`.

```yaml
- id: flag
  type: scalar
  lifetime: episode
  expression: "where(amount >= 80.0, 1.0, 0.0)"
  initial_value: 0.0
  bounds: null
  readable_by: [engine, agent]
  writable_by: [engine]
  exposed_to: [agent]
  semantic_type: custom
  normalization: {kind: minmax, clip: true, min: 0.0, max: 1.0}
```

Hide `flag` in the amount pack and `amount` in the flag pack. On the hidden
member set `exposed_to: []` and remove `semantic_type` and `normalization`.
In both packs set `run.identity.episodes` to 18 and
`run.envelope.checkpoint_interval` to 1. In both copies of `learning.yaml`
set `evaluation.epsilon` to 0.0 and add this declaration at the top level.

```yaml
measures:
  fatigue_end:
    source: {variable: fatigue, stat: final}
    select: "true"
    perspective: actor
    aggregate: {over: worlds, by: mean}
    empty: null
    better: lower
```

Set `AMOUNT` and `FLAG` to the two pack directories. This Bash example
uses the checkpoint reader from the Dispatch example.

```bash
study=$(mktemp -d)
for side in amount flag
do
  pack=$AMOUNT
  if [ "$side" = flag ]; then pack=$FLAG; fi
  CUDA_VISIBLE_DEVICES='' PYTHONPATH=src uv run python scripts/learning_check/train_worker.py \
    --pack "$pack" --level L0 --episodes 18 --out "$study/$side"
done
CUDA_VISIBLE_DEVICES='' uv run python scripts/compare_runs.py \
  --a "$AMOUNT" L0 "$(read_dispatch_checkpoint amount)" --a-policy latest \
  --b "$FLAG" L0 "$(read_dispatch_checkpoint flag)" --b-policy latest \
  --treatment information --measure fatigue_end --episodes 1
```

The [test](../../tests/test_townlet/integration/test_run_comparison.py)
checks 20 updates per policy, then 32 transaction inputs in each of two
held-out worlds. The first amount is the initial value. Each later amount
comes from the previous transition. The comparison checks all 64 ordered
readings by digest. It permits different choices, fatigue and payments.

## Which random values must match

Every random draw in the level is one of three kinds.

- **An external input** is a draw that no choice can reach. Its value
  depends only on the clock, constants, other external inputs and its own
  past. The weather in [variables](variables.md#random-draws) is
  one. Others are a random starting value, the random layout and start of
  an [arena](declarations.md) and the first placement of items. Both sides
  must have met the same values, under either treatment.
- **A draw that play can change** is one that a policy can cause, prevent
  or alter, directly or through another value. Examples are a draw in an
  action, an affordance, an effect, an item program or a `requires`, the
  replacement of an item, and a rule that draws around the worker's
  fatigue. A drawn change to a value that actions also write counts too.
  The same seed does not make these alike for two policies.
  `runs.a.play_draws` and `runs.b.play_draws` name each draw and what
  reaches it.
- **A draw in the reward** sets what a step pays after the step has
  happened. No world, policy or measure reads it, so it never withholds
  a pair. `runs.a.pay_draws` and `runs.b.pay_draws` name these draws.

What a draw that play can change does to the pair depends on the treatment.

- **Reward.** The pair stands. A random payoff or a replaced item is a
  consequence of what the policy did, so it belongs in the difference.
  `chance_note` says that the difference includes chance after the two
  policies part. Use more `--episodes` or evaluation worlds to average it.
- **Information.** The pair is withheld and `mismatches` names each draw,
  because this treatment claims that both policies met the same events.

If a draw is an external input in one run and play can change it in the
other, the two worlds differ and neither treatment pairs them.

A value kept between episodes with `lifetime: persistent` counts as
changed by play when the level has a stop, because a policy can end an
earlier episode sooner. Its random starting value is compared in the first
episode.

One policy can end its world sooner than the other. The comparison then
checks every input at the decisions both sides made, by episode, world,
tick and draw. The rest were met by one side only. They are listed as
unmatched and are never a mismatch. A list with a missing entry is still
refused.

## Read the JSON

In `run-comparison-v6` check `paired` first. On a mismatch,
`mismatches` identifies the differences, `runs.a` and `runs.b` keep their
own scores and world records, and `mean_a_minus_b` is null. The command
still succeeds when both evaluations are valid. An invalid publication,
duplicate or measure missing from both sides is an input error.
A changed limit appears by name, such as `execution_limits.max_delay_ticks`.
Read each side's value in `runs.a.protocol` and `runs.b.protocol`.
For different [practice stages](practice.md) it says what each side played.

- `played` in each run is the policy, spelled as the option takes it.
  `policy.parameter_digest` identifies its parameters, and `policy_contract`
  the observation, actions and network that give them a meaning.
  `work` counts the accepted batches and optimiser updates behind that
  policy. For a candidate they stop at the batch that earned its score.
- `selection` records how a side chose its actions, with its policy mode,
  epsilon and draws. `selection_note` says when the two sides differ. This is
  normal against a baseline. Two saved models that choose in different ways do
  not pair.
- Each run identifies the training seed, evaluation seed, checkpoint,
  reward, published inputs and binding warnings.
  `training` records that save's work, cuts and interruptions.
  `trained_policies` is zero for an untrained network, one after updates.
  For a baseline it is zero, and `work`, `training` and `zero_updates` are
  null. The run, seed and checkpoint then name only its reference.
  `evaluation_repeats` counts plays of that policy. Check
  `distinct_trained_runs` and `same_source_run` across the pair. Two
  saved models of one run share a training history, and `history_note`
  says so.
- `protocol` names the common inputs. `family_differences` records the
  changed resume identities. `publication_changes` shows what each agent
  could see. A rate has unit `fraction`, elapsed decisions use
  `live_transitions` and final readings use the authored variable or
  expression scale. The declaration identifies that scale's source.
  Hamlet assigns no physical unit to a scalar.
- `worlds` pairs samples by episode, world ID and world episode sequence.
  Each side reports its reading, action counts, live transitions, events,
  stop and reward. `excluded_sides` names any missing samples.
  `input_digests` holds the inputs both sides met and `paired_input_events`
  counts them. `a.unmatched_inputs` and `b.unmatched_inputs` hold those only
  one side reached. `unmatched_input_events` counts them for each side. Read
  the two `live_transitions` with them.
  `paired_world_episodes` counts world episodes eligible on both sides.
- `episodes` keeps each side's own aggregate and sample counts. For the
  difference, the command recomputes the declared mean, minimum or maximum
  separately on the same common eligible worlds. An empty fallback
  contributes no score.
- Each run's `summary` describes its own eligible episode aggregates.
  `mean_a_minus_b` averages differences across episodes with at least one
  shared sample. A positive value favours A for `better: higher` and B for
  `better: lower`. A null direction leaves preference open. With no
  shared samples the difference is null.
