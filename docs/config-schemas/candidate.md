# Training candidate

A `candidate` declaration keeps one of the models a run trains, chosen from the run's own
training results. It never changes learning. The latest safe save stays separate, and a run
resumes from that save and not from the candidate.

The declaration is optional. A pack declaration applies to each level without its own. A
level replaces the whole declaration.

```yaml
candidate:
  measure: goal_rate
  every: 1
  compare_within: run
  min_samples: 1
  replace: "score > best_score"
```

| Field | Meaning |
| --- | --- |
| `measure` | A [declared measure](measures.md) of this level. Its batch result is the score |
| `every` | Accepted batches between two decisions |
| `compare_within` | `run` compares with the best of the whole run, `stage` with the best of the same [practice stage](practice.md) |
| `min_samples` | Fewest eligible samples that give a score. A batch with fewer leaves the candidate alone |
| `replace` | Whether the new score takes over |

Every field is required. The first eligible score becomes the candidate without a comparison.
After that `replace` decides, and reads only these names:

| Name | Type | Meaning |
| --- | --- | --- |
| `score`, `best_score` | float | The new result and the candidate's |
| `samples`, `best_samples` | int | Eligible samples behind each |
| `stage`, `best_stage` | int | Practice stage of each. Always 0 without a plan |

The rule states the direction and what a tie does. `score > best_score` keeps the earliest
of equal results. `score >= best_score` keeps the latest. Use `<` for a measure where lower
is better. The measure's `better` field does not choose for you.

A rule without a value, such as `score / best_score > 1.05` when the best score is 0, decides
nothing. The held model stays, the batch records `rule_failed` with the reason, and training goes
on. The best score is still 0 at the next batch, so write the case out:
`where(best_score > 0.0, score > 1.05 * best_score, score > 0.0)`.

With `compare_within: run` the run holds one model. With `stage` it holds one for each stage
that gave a score. Every checkpoint contains the held models, so each adds the size of the
network's weights to every save.

The model is the one held when the batch was accepted. The batch's score belongs to the stage
it practised, even when the same batch moves practice on.

The score comes from training episodes, with exploration. It is not a held-out result. When a
work budget cuts a batch, only the worlds that finished are samples, and those tend to be the
quick ones. Set `min_samples` near the number of worlds to leave such a batch out.

## Play the candidate

[Evaluation](evaluation.md#running-a-policy) plays the learner in a checkpoint. Add `--candidate` to
play the held model of the same checkpoint in the held-out worlds.

```bash
uv run scripts/evaluate_policy.py --config configs/test/practice_counters --level L0_counters \
    --checkpoint "$CHECKPOINT" --episodes 2 --practice-stage near --candidate
```

With `compare_within: run` that is the only held model, whatever stage you play. With `stage` it
is the model of the played stage. The command refuses when the checkpoint holds none, or when the
pack now declares another rule or measure than the one that chose it. Both models come from one
file, which Hamlet [reads as data](../../SECURITY.md#trust-boundaries). Its digest does not
show who made it.

To see whether the training after that batch helped, [compare](comparison.md#choose-what-each-side-plays)
the latest learner with the candidate of the same checkpoint. Here a higher `goal_rate` is better, so
a positive difference favours the learner. The command refuses when both are the same model.

```bash
uv run scripts/compare_runs.py --measure goal_rate --episodes 2 --practice-stage near \
    --a configs/test/practice_counters L0_counters "$CHECKPOINT" --a-policy latest \
    --b configs/test/practice_counters L0_counters "$CHECKPOINT" --b-policy candidate
```

## After a restart

A checkpoint has two roles, and both are recovered from the same file.

| Role | Recovered by |
| --- | --- |
| The latest learner | Starting the run again. It continues from the latest save, with that save's replay, clocks and practice stage |
| The candidate | Evaluating a save with `--candidate`. The run also keeps comparing new scores with it |

A run never resumes from a candidate. A selection made after the last save is lost with its batch
when a run is interrupted, and repeated when that batch is played again. Rewinding to an
older save brings back the candidates of that save.

Changing the rule or the measure starts a new selection. The earlier models stay in the
checkpoint as `closed` history. They take no part in later comparisons, and `--candidate` does not
play them. To play one, evaluate a save from before the change with the declarations of that time.

## What each batch records

The `candidate` entry of the [batch receipt](practice.md#what-each-batch-records) is null without
a declaration. Otherwise it holds

| Field | Meaning |
| --- | --- |
| `learner`, `measure` | The level that trained and the measure compared |
| `evidence` | Always `in_sample`: the score comes from training |
| `stage` | The practice stage this batch scored, null without a plan |
| `score`, `samples` | The batch's result. The score is null without an eligible sample |
| `outcome` | `selected`, `kept`, `no_score`, `rule_failed`, or `not_due` between two decisions |
| `failure` | Why the rule had no value, otherwise null |
| `held` | Every held model after this batch, without its weights |

Each held model names its `batch_episode`, `stage`, `score`, `samples`, `measure`,
`optimizer_updates`, `rule_hash`, the `reason` it was chosen (`first_score` or `rule`) and the
`replaced_batch` whose model it replaced.

`candidate_hash` is recorded with the run and never gates resume.
