# First three recovery repairs

**20 December 2026 · Local changes on `9febd1e72c8` (0.2.1).**
The [comparison](GAP_ANALYSIS.md) describes the merge. This review covers
the three OpenSpec changes tested together in the main checkout. Hamlet
[left recovery on 23 December 2026](recovery-exit.md#the-exit-decision).

## Declarations

A file rename could change which job a worker took. Authors now give
each contributor to a split ordered list a distinct integer
[`fragment_order`](../../docs/config-schemas/declarations.md#identity-fragments-and-order).
Single lists keep their authored order. Missing priorities identify the
contributors. Inspection shows the selected brain, actions, phases, writes,
origins, limits and warnings. A caller editing an inspection result cannot
change the experiment another caller runs.

The [combined test](../../tests/test_townlet/integration/test_ordered_sampling.py)
reverses file discovery order, with Job at 10 and Bed at 20. In spatial
and aspatial runs the first interaction still pays 10 in both worlds.
The same command reads zero before a write, then twice reads one tenth
of the saved rate. The successor publishes one new rate. Fresh compilation,
cache use and reloading agree on draws, effects and effective identities.
The clipping warning follows the renamed source.

The server verifies a snapshot before training. The viewer uses that copy.
An [episode override](../../docs/config-schemas/run.md#launch-overrides)
sets a launch limit. A seed override selects the run and must match on resume.

## VFS

After a restock from 2 to 8, a named fraction and the inline expression
both read 0.8. Within the simultaneous write phase both read 0.2. Saved
values, history and sampled rates retain their original meanings. A shared
calculation can reuse a result only within the [same evaluation](../../docs/config-schemas/variables.md#transition-phases-and-evaluation-order).
Invalid rows travel with their values. A valid guard can exclude a bad
index. Selecting it reports the failing read.

One rule over 1,024 CPU rows, one thread, 16 alternating batches. Each
pair shows the baseline and the repair. Times are medians. Storage is
peak extra live tensor storage and peak Python allocation, measured separately.

| Doublings | Additions | Time (µs) | Tensors (KiB) | Python (bytes) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1 → 1 | 48.0 → 48.2 | 19 → 19 | 2,965 → 2,973 |
| 4 | 15 → 4 | 208 → 87 | 40 → 25 | 4,181 → 3,357 |
| 8 | 255 → 8 | 2,841 → 137 | 60 → 25 | 5,589 → 3,485 |

Nine doublings took nine additions, down from 511. Binding literals at
launch also removed 24 repeated constructions of the same float across
two worlds at reset and three steps in the [profile and action test](../../tests/test_townlet/unit/vfs/test_profile_action_binding.py).
These figures measure individual operations. Trainer throughput depends
on the rest of the experiment.

### An editable set of sparse codes

The fog report and transaction alert both selected codes 2, 5 and 1,000,003.
Four rows agreed across the three formulations. Pairs below give the
signal and transaction examples respectively. Expression size excludes
the separate vector declaration.

| Form | Characters | Checked expression (bytes) | Packed vector (bytes) | Vector per world (bytes) | Work per row |
| --- | ---: | ---: | ---: | ---: | --- |
| Explicit comparisons | 75 / 72 | 677 / 682 | 0 | 0 | 3 comparisons |
| Sparse integer vector | 108 / 105 | 847 / 852 | 8 | 24 | 3 gathers and 3 comparisons |
| Dense lookup | 55 / 44 | 607 / 604 | 1,000,009 | 8,000,032 | 1 gather and 1 comparison |

With largest ID 8 the dense vector used 72 bytes per world. Holding the
large maximum fixed and increasing the set to 32 codes took 32 comparisons
and 417 / 530 characters, or 32 more gathers and 826 / 939 characters with
the sparse vector. Dense storage grows with the largest ID. Both alternatives
repeat the test for every member.

**Now available.** [`one_of(code, 2, 5, 1000003)`](../../docs/config-schemas/expressions.md#logic-and-masks)
prepares the set once and tests exact membership with one search. An author
names it in a [function](../../docs/config-schemas/functions.md) and edits it
there. Mutable collections still need their current contents.

One membership test over 4,096 rows, median microseconds. The explicit form
compares the code with each member in turn. Storage is the whole set, shared
by every world.

| Members | CPU, explicit → `one_of` | CUDA, explicit → `one_of` | `one_of` storage (bytes) |
| ---: | ---: | ---: | ---: |
| 3 | 59 → 40 | 110 → 58 | 24 |
| 32 | 574 → 58 | 792 → 120 | 256 |
| 1,000 | not measured → 57 | not measured → 62 | 8,000 |

A dense table of 1,000,004 codes needed 8,000,032 bytes for each world.

## Randomness

An extra decision in one world leaves the other world's frozen scores,
choices and dropout draws unchanged, including when rows move. Training
can still share a learner or curiosity state deliberately. Failed selections
and rejected commands leave the next accepted decision reproducible.

An unrelated command can draw without shifting a later draw. Repeated
sites on the same route still use local order. For example, two samples
with the same distribution and destination count as successive occurrences
even if the parameters differ. Use distinct named results for independent
sites. See [command draws](../../docs/config-schemas/effects.md#command-draws).

The [inspection report](../../docs/config-schemas/variables.md#random-draws)
identifies named samples and the draws shared across a rule's writes.
The same expression written into each write's own condition draws separately.

The table gives median microseconds per selection for **8 / 128 live
worlds** in reverse order. Five sets of 100 warmed batches used fixed
inputs, including stream activation, forward pass and selection.

| Device | Policy | Greedy | Monte Carlo dropout |
| --- | --- | ---: | ---: |
| Ryzen 7900X3D, one thread | MLP | 77 / 235 | 141 / 506 |
| Same CPU | Three-layer LSTM | 351 / 661 | 414 / 1,119 |
| RTX 4060 Ti | MLP | 167 / 96 | 325 / 336 |
| Same GPU | Three-layer LSTM | 340 / 356 | 679 / 1,043 |

These are shared-host timings. Reproducibility checks compare like devices.
The tests do not establish bitwise equality between CPU and CUDA.

## Upgrading a pack or run

1. Give split ordered lists explicit priorities. Write seeds and episode
   counts as integers. Recompile with config schema 5.1.0 and compiler 0.2.0.
   Artifact 1.97 rejects 1.96 with instructions to recompile.
2. Keep old saves with their original software. Checkpoint 38 identifies
   the draw domains. Admission rejects version 37 for resume and transfer.
   Recompiling the pack cannot convert an old checkpoint.
3. Read the stochastic identities and effective seeds from
   `policy-evaluation-v10` or live protocol 4.1.0. The live viewer sends
   its version on `episode_start` and subsequent frames.

Across 58 valid shipped packs and 83 levels the compiled schema changed,
as did `vfs_hash` and `resume_gate_hash`. The VFS semantics marker is
`consumer-snapshot-v1`. The command draw domain is
`townlet.simulator.command-draw.v2`. Token schema, layout and brain hashes
were unchanged in that comparison.

## Verification

Python 3.14.10, PyTorch 2.15.0. The [local gate](../../CONTRIBUTING.md#the-local-gate)
covered Ruff, Black including scripts, mypy, the defaults check, the generated
expression reference and the compiler CLI. Of 61 pack directories, 58
compiled and three intentionally invalid examples were refused.

- CPU suite with branch coverage enabled, 16,014 passed, 296 skipped,
  92% coverage. All 75 launch, resume and runner tests also passed with
  resource warnings treated as errors.
- CUDA suite with two RTX 4060 Ti devices, 2,126 passed including the
  eight cases that require both devices. The combined rename and draw
  test covered spatial and aspatial runs on both CPU and CUDA.
- The performance directory passed all 31 tests run directly. The
  `perf` marker alone selected none. The viewer passed 59 tests on both
  Node 24.13.0 and the [recommended 24.15.0](../../frontend/README.md#prerequisites).
  Both production builds were byte-identical.
- Dispatch A and B trained for 32 episodes each and reported 1.0 and 0.0
  for `dispatch_rate` on two held-out worlds. This checks the comparison
  path only.
- The aspatial run stopped after two episodes and resumed after both
  fragments were renamed. At five episodes, each CPU and CUDA run matched
  its uninterrupted control through 47 updates. Episode data apart from
  timestamps, both networks, optimiser, replay and clocks agreed. A refused
  seed change left the database, saves, event files and snapshots unchanged.
- In Chromium, the three-episode checkpoint displayed 3 / 3 episodes on
  the recorded scale and 3 / 6 with a viewer override. The resumed
  aspatial run showed 5 / 5 without a grid.
- The [minimal training example](../../docs/config-schemas/run.md#launch-overrides)
  completed 200 CUDA episodes across eight worlds with seed 7. It started
  before the final inspection and viewer edits. The final viewer loaded
  that save, reported 200 / 200, and used seed 1042 for policy dropout.
  Two evaluations of the save with seed 77, two episodes and an eight-tick
  cap produced identical reports. These checks establish reproducibility
  for that run and say nothing about convergence.
- In the [README transfer](../../README.md#transfer-a-policy), the recipient
  began with zero updates. Of its 24 online network entries, 23 matched
  the donor exactly and all 23 changed during the next 13 updates. The
  source checkpoint, database and run declaration stayed byte-identical.
  This exercises continued training inside Hamlet. External export is
  still future work.

All results are local. CI, merge and release checks remain outstanding.
