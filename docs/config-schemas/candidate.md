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

With `compare_within: run` the run holds one model. With `stage` it holds one for each stage
that gave a score. Every checkpoint contains the held models, so each adds the size of the
network's weights to every save.

The model is the one held when the batch was accepted. The batch's score belongs to the stage
it practised, even when the same batch moves practice on.

The score comes from training episodes, with exploration. It is not a held-out result. Use
[evaluation](evaluation.md) for that.

`candidate_hash` is recorded with the run and never gates resume.
