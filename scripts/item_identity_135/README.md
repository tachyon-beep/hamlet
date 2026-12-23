# Item identity experiments for issue #135

Two sets of scripts ask what an agent can learn about an item's **type** from its
observation. Both use copies of `configs/test/items_smoke` with two item types, `alpha`
and `beta`, whose `use` programs affect different meters.

The [recorded results](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/item_identity_135/results) are historical measurements from before A44,
kept in the Git history. Revision
`b22e40ffb1` contains the builder and original slot regimes. Current scripts
author one group per item type in `groups.yaml`. Each catalog declares its arena,
projection and actions. With slots, the packs expose `GET` followed by `USE_SLOT_n`
and `DROP_SLOT_n` in slot order. The slot-free A44 probes keep the same use
commands without offering an item action. The `shared` comparison now has
two equal rosters, matching `identical`. SHIFT moves the same shuffled owners
as INTER. Use fresh output directories because existing packs, shards and jobs
are preserved. See the [rollout and production measurements](../../docs/experiments/a44-encoder-join.md)
for A44's decision.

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
| `join_encoding.py` | Follow-up: join-lane transforms and the `TokenSetEncoder` subclass that widens rows outside the tree. |
| `ext_common.py` | Follow-up: network builder, held-out split and training loop shared by the two scripts below. |
| `state_common.py`, `state_train.py`, `state_verify.py` | Follow-up: a per-instance item value read through the join. |
| `types_train.py`, `types_verify.py` | Follow-up: four item types through a type lane, a learned row per type, or traits. |
| `ext_report.py` | Follow-up: tabulates jobs of `binding_train.py`, `state_train.py` and `types_train.py`. |

`packlib.make_pack` requires `packs_dir` for the generated pack and `rule_grouping`
for its appearance rules. For any type beyond alpha and beta, pass the commands
for its `use` program in `more_use`. The probe uses
`per_placement`, one rule per placement in the order given. The binding experiment uses
`per_type`, one rule per type, because a world there can hold several items of one type
and the compiler refuses two rules for one type. The two agree when each type is placed
at most once.

## Probe: can the observation tell the two types apart?

The probe trains nothing. It compiles pairs of packs that differ only in item type and
compares their real observations tensor for tensor.

`probe_matrix.py` measures:

- **Cells 1 to 3.** One item at a fixed cell, type alpha against type beta, on the ground,
  held and after use. The comparisons cover absence of exposed members (`none`),
  equal member rosters (`shared` and `identical`), different normalization
  (`different`) and a member on one type only (`one`).
  Each line reports SAME or DIFF for the whole observation, each token type's rows, the
  expanded rows a `token_set` encoder reads, and the multiset of present expanded rows.
- **Cell 4.** Two items under reordered appearance rules, swapped types, reordered catalog
  and reordered item groups.
- **Cell 5.** A far item under partial vision against an empty world, with a near item as control.

`probe_compiler.py` measures:

- **Cell 6.** For 4 exposures, 2 vision settings and 7 brains: whether the pack compiles,
  its binding degradations and advisories, and each warning.
- **Cell 7.** Which pack and level hashes change under eight catalog edits.

`check.out` is the compiler's `check` command on four of the cell 6 packs.

```sh
mkdir -p "$OUT/probe"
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

`binding_verify.py` checks each exposure mode for the requested number of contiguous
shards starting at world zero. Use a fresh directory. It audits all three modes before
creating the training files and refuses to overwrite an existing dataset. With
`--nverify 0` during generation, it reports that the real beta-first check was skipped.
The audit measures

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
uv run python scripts/item_identity_135/binding_verify.py --out "$E" --shards 12 --n-train 5000 > "$E/verify.out"
seq 0 69 | xargs -P 4 -I{} uv run python scripts/item_identity_135/binding_train.py \
  --out "$E" --runs runs --job {} --steps 3000 --n-train 5000 --join identity --lr 2e-3 --schedule linear
uv run python scripts/item_identity_135/binding_report.py --runs "$E/runs" > "$E/results.txt"
```

`results_long.txt` holds four longer jobs. Its rows have 2, 1 and 1 seeds, and one row
used 8000 steps. It is not a full repeat.

```sh
for j in 25 26 45; do uv run python scripts/item_identity_135/binding_train.py \
  --out "$E" --runs runs_long --job $j --steps 15000 --n-train 5000 --join identity --lr 2e-3 --schedule linear; done
uv run python scripts/item_identity_135/binding_train.py --out "$E" --runs runs_long --job 30 --steps 8000 --n-train 5000 \
  --join identity --lr 2e-3 --schedule linear
uv run python scripts/item_identity_135/binding_report.py --runs "$E/runs_long" > "$E/results_long.txt"
```

`binding_train.py --list` prints the number of jobs (80). Job order is arm, then brain, then seed. Jobs 0 to 69
are the recorded run. Jobs 70 to 79 are an arm added later (`B*`, see "Follow-up experiments").

`binding_train.py` requires three arguments that the recorded 70-job run did not have: `--join`, `--lr` and
`--schedule`. `--join identity --lr 2e-3 --schedule linear` is what that run did. The same `identity` code
path was checked against the recorded numbers (see "Follow-up experiments").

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

The [recorded results](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/item_identity_135/results) hold the six outputs, on CPU. The only edits are that the absolute
output directory in `compiler.out` is written as `<out>` and trailing whitespace is removed.

`join_scale.txt` is a seventh file. It records runs of a scratch variant of `binding_train.py`
that multiplies the two join lanes by a scale. That variant is not in this directory. Its key rows are
now reproduced from the tree by `binding_train.py --join xC`; see `join_repro.txt` below.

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

## Follow-up experiments

These fill four gaps the review listed as not done. All are supervised, CPU-only and use the data the
binding experiment generated (`$E/data_<mode>.pt`). Every training script takes its budget explicitly:
`--steps`, `--lr`, `--schedule` and, where a join is read, `--join`. None has a default.

What each arm's input is:

| Arm | Observation tensors | Rows widened outside the tree |
| --- | --- | --- |
| `binding_train.py --join identity` | real reset observations; slot regimes are the permutation `binding_verify.py` checks bit for bit against real beta-first packs | no |
| `--join xC` | the same, with `item_slot` and `owner_slot` multiplied by 13 | no |
| `--join fourier4`, `fourier8`, `binary8` | the same, join lanes zeroed and replaced by a code | yes: 8, 16 and 8 lanes on `item` and `variable_element` rows |
| `state_train.py --arm join` | the same real `identical` observations with the value lane of each item's `charge` row overwritten (synthetic values; the write is checked by `state_verify.py`) | only if `--join` is a code |
| `state_train.py --arm on_row` | as above, value also on the item row | yes: 1 lane on `item` rows |
| `types_train.py` | real `none` observations; the four-type labelling is assigned outside the tree (`types_verify.py` checks real four-type packs publish the same tensors) | yes: 1 lane (`ordinal`) or a learned row per type or trait added inside the item row encoder (`embed`, `traits`) |

### Join transforms (`--join`)

`join_encoding.py` defines them. Each is a function of the integer slot index `s` and is applied to both
ends of the join: `item_slot` on the item row and `owner_slot` on every item-scope variable row.

| `--join` | Lanes |
| --- | --- |
| `identity` | `s / 13`, as the tree publishes it. The network and observation are untouched. |
| `xC` | `s`. The two existing lanes are multiplied by the capacity. No lane is added. |
| `fourier4` | The two existing lanes are zeroed. 8 lanes are appended: `sin(2πs/P_k)` and `cos(2πs/P_k)`, `P_k = 64^((k+1)/4)`, k = 0..3 (periods 2.83, 8, 22.6, 64). |
| `fourier8` | As `fourier4` with 16 lanes, `P_k = 64^((k+1)/8)`, k = 0..7 (periods 1.68 to 64). |
| `binary8` | The two existing lanes are zeroed. 8 lanes are appended: bit b of `s` as +1 or -1, b = 0..7. |

The code widths do not depend on the capacity. The appended lanes do not exist in the token contract:
`JoinTokenSetEncoder` subclasses the real `TokenSetEncoder` and widens the first Linear of the two row
encoders. Absent rows and variable rows that are not item-scope get an all-zero code.
In training under `INTER` only slots 0 to 3 are occupied, so 6 of the 8 `binary8` lanes are constant there.

`B*` (jobs 70 to 79) is arm B trained under `SPREAD`: every item sits at a uniformly random slot of the
whole arena, so all 13 slots occur in training. Every job now also reports `test_SPREAD`.

```sh
# join-scale reproduction and the encoding candidates: arm B, interaction_mlp + mean (jobs 25-29), linear + attention (30-34)
for c in identity xC fourier4 fourier8 binary8; do
  for j in 25 26 27 28 29; do echo "--runs join_${c}_12000_constant --job $j --steps 12000 --join $c --lr 1e-3 --schedule constant"; done
done > "$E/jobs.txt"
for c in identity xC; do
  for j in 25 26 27 28 29; do echo "--runs join_${c}_3000_linear --job $j --steps 3000 --join $c --lr 2e-3 --schedule linear"; done
done >> "$E/jobs.txt"
for c in identity xC fourier4 fourier8 binary8; do
  for j in 30 31 32 33 34; do echo "--runs join_${c}_3000_linear --job $j --steps 3000 --join $c --lr 2e-3 --schedule linear"; done
done >> "$E/jobs.txt"
for c in identity xC fourier4 binary8; do
  for j in 70 71 72 73 74; do echo "--runs spread_${c}_12000_constant --job $j --steps 12000 --join $c --lr 1e-3 --schedule constant"; done
done >> "$E/jobs.txt"
xargs -P 4 -L 1 uv run python scripts/item_identity_135/binding_train.py --out "$E" --n-train 5000 < "$E/jobs.txt"
uv run python scripts/item_identity_135/ext_report.py --runs "$E"/join_* "$E"/spread_* > "$E/join_encoding.txt"
```

### A changing item value through the join

`state_train.py` gives every item a `charge` value drawn uniformly on [0, 1) per instance. The label is the
sum over items of `value * (x - y + 0.5)`, so a reader must know which item holds which value. Item type is
not in the label. The pack format gives an item variable one initial value per group.
This historical reset probe writes per-instance values into the value lane of real observations.
`state_verify.py` compiles real packs whose `charge` starts at other values and checks that write.

```sh
uv run python scripts/item_identity_135/state_verify.py --out "$E" --n 24 > "$E/state_verify.out"
st() { uv run python scripts/item_identity_135/state_train.py --out "$E" --runs state --n-train 5000 "$@"; }
for s in 0 1 2 3 4; do
  for c in identity xC fourier8 binary8; do st --arm join --brain imlp --join $c --seed $s --steps 12000 --lr 1e-3 --schedule constant; done
  for c in identity xC fourier4; do st --arm join --brain attn --join $c --seed $s --steps 3000 --lr 2e-3 --schedule linear; done
  st --arm on_row --brain imlp --join identity --seed $s --steps 3000 --lr 2e-3 --schedule linear
  st --arm join --brain flat --join identity --seed $s --steps 3000 --lr 2e-3 --schedule linear
done
uv run python scripts/item_identity_135/ext_report.py --runs "$E/state" > "$E/state.txt"
```

### Four types: ordinal lane, learned row per type, traits

`types_train.py` gives each item one of four types at random and asks for the sum over items of
`W[type] * (x - y + 0.5)` with `W = (+1, -1, +0.5, -0.5)`. The arms are `ordinal` (one lane holding
`(index + 1) / 4`), `embed` (a zero-initialised learned row per type, selected by a per-row type index and
added where `TokenSetEncoder._encode_rows` adds an effect row's learned identity) and `traits` (no per-type
row; t0 and t1 both carry trait A, t2 carries B, t3 carries A and B). Each job also reports, for every pair
of types, how far the output moves when the two types are exchanged, and for `embed` a catalog reorder with
the learned rows carried by key and without.

```sh
uv run python scripts/item_identity_135/types_verify.py --out "$E" --n 24 > "$E/types_verify.out"
for ab in "ordinal flat" "ordinal imlp" "ordinal attn" "embed imlp" "embed attn" "traits imlp" "traits attn"; do
  for s in 0 1 2 3 4; do echo "--arm ${ab% *} --brain ${ab#* } --seed $s"; done
done | xargs -P 4 -L 1 uv run python scripts/item_identity_135/types_train.py --out "$E" --runs types \
  --steps 3000 --lr 2e-3 --schedule linear --n-train 5000
uv run python scripts/item_identity_135/ext_report.py --runs "$E/types" > "$E/types.txt"
```

### Follow-up CPU time

Same 4-core host, one thread per job, four jobs at once. Times are per job, in the training loop; add about
4 seconds of start-up.

| Job | CPU time per job |
| --- | --- |
| `binding_train.py`, `interaction_mlp` + mean, 12,000 steps | 100 to 125 seconds |
| `binding_train.py`, `interaction_mlp` + mean, 3,000 steps | 25 seconds |
| `binding_train.py`, linear + attention, 3,000 steps | 115 to 125 seconds (the `identity` row shows about 300: the host was shared then) |
| `state_train.py`, `interaction_mlp` + mean, 12,000 steps | 92 to 100 seconds |
| `state_train.py`, linear + attention, 3,000 steps | 110 to 150 seconds |
| `types_train.py`, 3,000 steps | 4 (flat), 17 to 19 (`interaction_mlp`), 64 to 68 (attention) seconds |
| `state_verify.py`, `types_verify.py`, 24 worlds each | under 30 seconds each |

Summed training-loop time of the recorded follow-up: about 100 minutes for the 60 join jobs, 37 for the 20 `B*` jobs,
65 for the 45 state jobs and 21 for the 35 type jobs. About 55 minutes of wall time on the four cores.

### Follow-up results files

All are verbatim script output, on CPU. Seeds are 0 to 4 in every row.

| File | Produced by |
| --- | --- |
| `join_repro.txt` | `ext_report.py` on the `join_identity_*` and `join_xC_*` directories |
| `join_encoding.txt` | `ext_report.py` on every `join_*` and `spread_*` directory |
| `state_verify.out`, `state.txt` | `state_verify.py`; `ext_report.py` on `state` |
| `types_verify.out`, `types.txt` | `types_verify.py`; `ext_report.py` on `types` |

How `join_repro.txt` compares with `join_scale.txt`:

- `--join identity`, jobs 25 to 34, 3,000 steps: every recorded number of the 70-job run is reproduced
  exactly (all five regimes, the probes, the learning curve).
- For every `identity` and `xC` row the per-seed `SHIFT` errors and training errors equal those in
  `join_scale.txt` to the digits recorded there, so the trained networks are the same. The `INTER` errors
  differ in the second or third decimal because the scratch variant drew the held-out slot shuffle first and
  `binding_train.py` draws it fourth from the same generator: the same worlds, a different shuffle.

Things to keep in mind when reading the files:

- Under `INTER` only slots 0 to 3 are ever occupied in training, so a join code has to tell four slots apart.
  `SHIFT` moves every item to slots 5 to 8. `B*` (`spread_*`) trains and tests with all 13 slots in use.
- The `probe_*` lines of `B*` rows are not printed: those probes re-deal items into slots 0 to n-1.
  `binding_report.py` would print them for jobs 70 to 79; do not read them.
- The reference lines (`counts_no_binding`, `values_without_binding`, `positions_only`, `t0_t1_merged`) are
  computed on the same held-out worlds as the errors beside them and do not depend on the slot shuffle.
- `types.txt`: `flat` with the ordinal lane is still improving at 3,000 steps (training error 0.18); it was
  not run longer.
- Not run: `fourier8` and `binary8` for the state task on linear + attention; `B*` on linear + attention
  (jobs 75 to 79); `flat_mlp` with any join code; any cross-capacity or cross-pack transfer of a code.
