# Item identity experiments for issue #135

Two sets of scripts ask what an agent can learn about an item's **type** from its
observation. Both use copies of `configs/test/items_smoke` with two item types, `alpha`
and `beta`, whose `on_use` effects differ.

All results here are **CPU-only**. Nothing was run on CUDA.

Run every command from the repository root. Each script that writes takes `--out DIR`
and writes only under that directory. Choose a directory outside the checkout. The
commands below use `$OUT`.

```sh
OUT=$(mktemp -d)
```

## Files

| File | Role |
| --- | --- |
| `packlib.py` | Shared pack builder. Writes a pack, compiles it and reads real observation tensors. |
| `probe_matrix.py` | Probe cells 1 to 5: observation comparisons. |
| `probe_compiler.py` | Probe cells 6 and 7: compiler findings and hashes. |
| `binding_common.py` | Binding experiment: world sampler, slot permutation and label. |
| `binding_generate.py` | Binding experiment: real reset observations, one compiled pack per world. |
| `binding_verify.py` | Binding experiment: merges the data and audits it. |
| `binding_train.py` | Binding experiment: trains one (arm, brain, seed) job. |
| `binding_report.py` | Binding experiment: tabulates a directory of jobs. |
| `results/` | The recorded outputs. |

`packlib.make_pack` requires two keyword arguments. `packs_dir` receives the pack.
`rule_grouping` chooses how placements become appearance rules. The probe uses
`per_placement`, one rule per placement in the order given. The binding experiment uses
`per_type`, one rule per type, because a world there can hold several items of one type
and the compiler refuses two rules for one type. The two agree when each type is placed
at most once.

## Probe: can the observation tell the two types apart?

The probe trains nothing. It compiles pairs of packs that differ only in item type and
compares their real observations tensor for tensor.

`probe_matrix.py` measures:

- **Cells 1 to 3.** One item at a fixed cell, type alpha against type beta, on the ground,
  held and after use. Five exposure settings: no item variable exposed (`none`), both types
  on one profile (`shared`), one profile per type with identical exposed variables
  (`identical`), with different normalization (`different`), and a variable on one type only (`one`).
  Each line reports SAME or DIFF for the whole observation, each token type's rows, the
  expanded rows a `token_set` encoder reads, and the multiset of present expanded rows.
- **Cell 4.** Two items under reordered appearance rules, swapped types, reordered catalog
  and reordered item profiles.
- **Cell 5.** A far item under partial vision against an empty world, with a near item as control.

`probe_compiler.py` measures:

- **Cell 6.** For 4 exposures, 2 vision settings and 7 brains: whether the pack compiles,
  its binding degradations and advisories, and each warning.
- **Cell 7.** Which pack and level hashes change under eight catalog edits.

`check.out` is the compiler's `check` command on four of the cell 6 packs.

```sh
uv run python scripts/item_identity_135/probe_matrix.py --out "$OUT/probe" > "$OUT/probe/matrix.out"
uv run python scripts/item_identity_135/probe_compiler.py --out "$OUT/probe" > "$OUT/probe/compiler.out"
for c in "c_01 (expose=none      vision=global  brain=flat_mlp                           [c_01] )" \
         "c_02 (expose=none      vision=global  brain=set none interaction_mlp/mean      [c_02] )" \
         "c_16 (expose=shared    vision=global  brain=set none interaction_mlp/mean      [c_16] )" \
         "c_19 (expose=shared    vision=global  brain=set learned interaction_mlp/mean   [c_19] )"; do
  echo "=== check $c"
  uv run python -m townlet.universe check "$OUT/probe/packs/${c%% *}" --level L0_smoke --ticks 30 --seed 1
  echo "exit=$?"
done > "$OUT/probe/check.out"
```

Each of the two scripts takes about 5 CPU-seconds. The four checks take a few seconds each.

## Binding experiment: can a brain bind item type to item position?

Each world holds 2 to 4 items at distinct cells, each alpha or beta with equal chance.
The label is the sum over items of `sign * (x - y + 0.5)` with sign +1 for alpha and -1
for beta. A reader needs the type of the item at each position to predict it. Training is
supervised regression on real reset observations. There is no reinforcement learning.

The reported number is mean squared error on held-out worlds divided by the error of
predicting the training mean. Zero is perfect. One is no better than the mean.

`binding_generate.py` compiles one real pack per world and stores its reset observation
with alpha's rule first (`AF`). For the first `--nverify` worlds it also stores the
observation with beta's rule first (`BF`). Three modes set what the item variables expose:
`none`, `identical` and `different`.

`binding_verify.py` measures:

- whether the tensor slot-permutation used in training reproduces the real beta-first
  observations bit for bit;
- how many observation columns vary, by token type;
- the errors of four untrained reference predictors, including one that knows type
  counts but not which item has which type.

`binding_train.py` trains one job. The arms are:

| Arm | Exposure | Training slot regime |
| --- | --- | --- |
| A_i | none | `INTER`: occupied slots shuffled, so type is independent of slot |
| A_ii | none | `AF`: alpha items always in the lower slots |
| B | identical | `INTER` |
| B' | identical | `BLOCK`: alpha-first or beta-first by a fair coin per world |
| C | different | `INTER` |
| D | none, plus an oracle type lane appended to each item row | `INTER` |

Each job reports the held-out error under `AF`, `BF`, `BLOCK`, `INTER` and `SHIFT` (every
item moved to slots unused in training). It also reports a slot-swap probe and a probe
that reassigns types while items stay in place.

`binding_report.py` prints one row per (arm, brain) with mean and sample standard
deviation over seeds.

### Reproduce

The recorded run used 6000 worlds per mode, 400 beta-first worlds, the first 5000 worlds
for training, 5 seeds and 3000 steps. `-P 4` runs four processes at once. Each uses one thread.

```sh
E=$OUT/binding
for m in none identical different; do for lo in $(seq 0 500 5500); do echo "$m $lo $((lo + 500))"; done; done \
  | xargs -P 4 -L 1 sh -c 'uv run python scripts/item_identity_135/binding_generate.py --out "$0" --mode "$1" --lo "$2" --hi "$3" --nverify 400' "$E"
uv run python scripts/item_identity_135/binding_verify.py --out "$E" --n-train 5000 > "$E/verify.out"
seq 0 69 | xargs -P 4 -I{} uv run python scripts/item_identity_135/binding_train.py \
  --out "$E" --runs runs --job {} --steps 3000 --n-train 5000
uv run python scripts/item_identity_135/binding_report.py --runs "$E/runs" > "$E/results.txt"
```

`results_long.txt` holds four longer jobs. Its rows have 2, 1 and 1 seeds, and one row
used 8000 steps. It is not a full repeat.

```sh
for j in 25 26 45; do uv run python scripts/item_identity_135/binding_train.py \
  --out "$E" --runs runs_long --job $j --steps 15000 --n-train 5000; done
uv run python scripts/item_identity_135/binding_train.py --out "$E" --runs runs_long --job 30 --steps 8000 --n-train 5000
uv run python scripts/item_identity_135/binding_report.py --runs "$E/runs_long" > "$E/results_long.txt"
```

`binding_train.py --list` prints the number of jobs (70). Job order is arm, then brain, then seed.

### Approximate CPU time

Measured on one 4-core cloud CPU host. Times are CPU time summed over processes.

| Step | CPU time |
| --- | --- |
| Generate, 36 shards | 22 minutes |
| Verify | 10 seconds |
| Train, 70 jobs at 3000 steps | 38 minutes in the training loops, plus about 4 seconds of start-up per job |
| Train, the four long jobs | 10 minutes |
| Report | under 1 second |

The attention brains dominate training time: about 2 minutes per job against 5 to 25 seconds for the others.

A quick pipeline check takes about 2 minutes: 300 worlds per mode with `--nverify 50`,
`--n-train 250`, and jobs 0 and 25 at `--steps 200`.

## Recorded results

`results/` holds the six outputs as recorded, on CPU. The only edits are that the absolute
output directory in `compiler.out` is written as `<out>` and trailing whitespace is removed.

`results/join_scale.txt` is a seventh file. It records runs of a variant of `binding_train.py`
that multiplies the two join lanes by a scale. That variant is not in this directory, so those
numbers cannot be reproduced from the tree yet.

| File | Produced by |
| --- | --- |
| `matrix.out` | `probe_matrix.py` |
| `compiler.out` | `probe_compiler.py` |
| `check.out` | the `check` loop above |
| `verify.out` | `binding_verify.py` |
| `results.txt` | `binding_report.py` on the 70 jobs |
| `results_long.txt` | `binding_report.py` on the four long jobs |

The scripts were moved here from scratch copies after the run. From this directory,
`matrix.out`, `compiler.out` (apart from the output path) and `verify.out` were
reproduced byte for byte, and jobs 0 and 25 reproduced every recorded number.
`check.out` matched except that the recorded file lacks the last `exit=0` line.
The other 68 jobs and the long jobs were not repeated.
