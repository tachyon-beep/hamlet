# Compare two runs

Choose one [declared measure](measures.md) and two published checkpoints.
[compare_runs.py](../../scripts/compare_runs.py) scores each checkpoint from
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
  --a configs/reference/dispatch_a L0 "$(read_dispatch_checkpoint a)" \
  --b configs/reference/dispatch_b L0 "$(read_dispatch_checkpoint b)" \
  --measure dispatch_rate --episodes 2
```

In the [CPU regression test](../../tests/test_townlet/integration/test_run_comparison.py),
A ships and B sorts on each of the four observations per side. This gives A a
`dispatch_rate` of 1, B a rate of 0 and a difference of +1. The held-out
worlds are `eval0` and `eval1` with seed 1042. The decision is deterministic
in this example. Repeating it checks the protocol. It provides no estimate
of how much the result varies across training seeds.

## Use your own runs

Each of `--a` and `--b` takes a pack directory, a level name and a
[checkpoint file](run.md#checkpoints-and-recordings). Supply the matching
configuration snapshot for each run and keep the checkpoint digest beside
its file. Use trusted local checkpoints. You can compare two seeds of one
experiment by supplying their separate snapshots, each with the training
seed used for that checkpoint. `--episodes` sets a positive number of
evaluation episodes per world, independently of the training budget.

- Each checkpoint must pass the evaluator's publication and identity checks
  against its own pack. Evaluation reads the publication without resuming training.
- Both inputs must agree on level name, physical declarations including
  terminals, ordered held-out world IDs, episode cap and the full authored
  evaluation protocol including seed, epsilon, policy mode, curiosity settings,
  reward metric and baseline declarations. The command uses checkpoint
  policies. For per-world `source_snapshot` curiosity, supply
  `--curiosity-source-world-ids` with one training ID per held-out world in
  order. The same mapping applies to both runs.
- `--measure` must name the same declaration on each side, including
  its source, aggregation, empty value and direction. Other reporting
  measures can differ. The training seed, training world count, brain,
  learner and drive can differ too.

## Read the JSON

In `run-comparison-v1`, `protocol` names the paired inputs. `measure` records
the selected declaration and unit. A rate is a fraction, a duration counts
live transitions and a final variable uses its raw scalar value. The latter
has `unit: null` because the variable schema declares no physical unit.

- `runs.a` and `runs.b` identify the source run, pack, level, training
  worlds and seed. Each includes the checkpoint's path, digest, save
  sequence and next training episode under `policy.checkpoint`, the reward
  and evaluation identities, curiosity settings and binding warnings.
- The evaluator records the compiled configuration hashes that gate
  resume in `run.family_hashes`. The comparison lists changed hashes for
  both sides in `family_differences`. This excludes display metadata and
  output settings. A different reward can change `evaluation_identity`
  while `protocol.world_identity` stays the same.
- `worlds` pairs samples by episode, world ID and world episode sequence.
  Each side shows the value, action counts, steps, ending and winning
  terminal with its outcome. A time cap contributes a sample and has no
  winning terminal.
- `episodes` keeps each declared aggregate across worlds, including a
  minimum or maximum, and its sample count. A pair is eligible when
  both counts are positive. An empty fallback contributes no score.
- Each run's `summary` describes its eligible episode aggregates with
  their count, mean, minimum and maximum. `mean_a_minus_b` averages
  raw differences across eligible pairs. A positive difference favors
  A for `better: higher` and B for `better: lower`. Without eligible pairs
  the difference is null. These are descriptive results for the supplied
  checkpoints.
