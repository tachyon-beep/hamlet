# World, reward and training repairs

These changes extend [the first three repairs](first-three-repairs.md) at
`39d876df33f`. The [shared examples and exit obligations](recovery-exit.md#working-on-repairs-4-to-6-in-parallel)
set the scope. Measurements below describe these particular workloads.

## What happened in the two experiments

In the [Schoolyard test](../../tests/test_townlet/integration/test_recovery_shift.py)
Job and Bed share a square. The author places Job first. A worker starts
with 20, pays a deposit, works twice, waits twice and starts again.
The seven balances are **17, 16, 18, 18, 15, 14, 23**. The first interruption
refunds 2 exactly once. The completed shift pays 10 in wages. No calendar
is required.

On decision tick 6 the worker completes Job. The successor matches
`shift_end`. The brain earns 2 for the work plus the actual novelty
bonus. The authored `min(combined, 2.0)` delivers **2 on this step**.
The recording and the sampled replay retain the bonus and the adjustment.
The report counts seven ticks and zero savers. A second episode brings
the training total to 14 transitions and 13 updates. Restoring the first
save produces the same learner, replay and random state as continuing.

In the [transaction comparison](../../tests/test_townlet/integration/test_run_comparison.py)
one agent sees the amount and the other sees a flag. Both evaluations
receive the same 64 events across two held-out episodes. A change to a
physical rule, a draw, the training horizon or an earlier budget cut
withholds the paired difference. Individual results remain available.
Replaying one trained policy on more inputs adds no training seeds.

The [interruption tests](../../tests/test_townlet/regressions/bac/test_shutdown_discards_open_episode.py)
use one world and a 32-transaction episode cap. The two launches that
reach 62 transactions have already attempted 15 updates.

| Intervention | Retained transitions | Retained updates | Consequence |
| --- | ---: | ---: | --- |
| Stop after 62 | 32 | 8 | Resume from the completed episode. The resumed and uninterrupted runs both finish at 96 transitions and 24 updates with identical state. |
| Set a budget of 62 | 62 | 15 | The second episode closes after 30 transactions. The run records that cut. |
| Fail on transaction 63 | 32 | 8 | The diagnostic identifies the failed calculation, world, actor, decision and safe checkpoint. Retrying reproduces the failure. |

Both examples ran from fresh, cached and reloaded declarations. Swapping
independent worlds or changing the neighbour's decisions left the other
world's readings, masks, subject, payments and draws intact at fixed
weights. These checks still use one actor per world.

## Format changes

Start a new run after updating the pack. Keep old outputs with the version
that wrote them. See [events and stops](../../docs/config-schemas/terminals.md),
[brain and reward binding](../../docs/config-schemas/drive.md),
[measure selection](../../docs/config-schemas/measures.md),
[grid disclosure](../../docs/config-schemas/declarations.md) and
[effect subjects](../../docs/config-schemas/effects.md).

"Previous" and "Current" are the versions before and after these three repairs.
Later work changed several again. [VFS](../../docs/architecture/VFS.md) gives the
current declaration, artifact, token and checkpoint numbers.

| Contract | Previous | Current |
| --- | --- | --- |
| Declaration schema, compiler, compiled artifact | 5.1.0, 0.2.0, 1.97 | 6.0.0, 0.3.0, 1.98 |
| Token encoding | token-2.1 | token-2.2 |
| Native save, population | 38, 21 | 39, 22 |
| Flat replay, uniform and prioritised | 8, 15 | 9, 16 |
| Sequence replay, uniform and prioritised | 15, 16 | 17, 18 |
| Metrics database, recording index, recording | 10, 8, 7 | 11, 9, 10 |
| Viewer, population telemetry | 4.1.0, 1.4.0 | 5.0.0, 2.0.0 |
| Policy evaluation, run comparison, policy transfer | v10, v1, v1 | v11, v2, v2 |

The [identity checks](../../tests/test_townlet/unit/universe/test_shipped_pack_identities.py)
compare 58 valid shipped packs with the previous implementation. All 83
levels retain their compact widths and layouts. The token encoding now
identifies the owner of a disclosed effect. For those levels
`token_type_schema_hash` changed from
`5381c6505095d4909b9342baccfc2b6a1d3dae8bf13da056f154884e3e7daa68` to
`56125837a547f7aad3f4511ac2e677b11c4dd21de564e8e0f0855311f8ef636b`.
Higher ranks can expand the fixed spatial rows. Shape alone cannot
establish compatibility.

Changed hashes cover arena, affordances, effects, variables and variable
schema, VFS, observation schema, actions and action schema, terminals,
drive, brain and pack brain, measures, level and resume admission.
Only Workshop changed its action hashes. Recompile before comparing a
level's actual contracts. For [trainable transfer](../../docs/config-schemas/brain.md),
the shared examples use a declared set encoder. Each fresh recipient
starts with the donor's online weights and empty replay. Its own updates
change inherited weights and leave the donor intact.

## Space and placement

The [100-axis path](../../tests/test_townlet/integration/test_spatial_capacity.py)
uses two cells per grid axis. A move on the last axis reaches the policy.
Two independent worlds ran ten steps twice. The second episode drew fresh
positions. Reloading after the first episode reproduced the uninterrupted
learner, observations, actions, rewards and random state. A matching
`token_set` recipient started with fresh replay and updated its own
parameters. The donor stayed unchanged. A flat network can resume its
own run. The transfer command requires a set encoder.

Four worlds each place two offers and an avoiding spawn. The first three
cases vary only empty area. The sampler ranks overlapping regions together
and uses integer offsets to skip blocked cells. It never allocates one
priority per empty cell in these spaces.

| Grid | CPU Python peak, bytes | Position tensors, bytes | CUDA peak increase, bytes | CPU µs | RTX 4060 Ti µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 × 32 | 11,608 | 192 | 1,024 | 42.8 | 56.9 |
| 1,024 × 1,024 | 11,952 | 192 | 1,024 | 43.9 | 57.1 |
| 1,048,576 × 1,048,576 | 11,888 | 192 | 1,024 | 45.1 | 57.4 |
| 100 axes of size 2 | 24,416 | 9,600 | 10,240 | 170.5 | 178.5 |

Seed 42, four episode sequences 1 through 4. Cold peaks use
`tracemalloc` or PyTorch device allocation including allocator rounding.
Times are medians of ten warm groups of twenty draws, one host thread
and synchronised GPU calls. The 1,024² case with 3,000 consecutive wall
cells took 8,754.9 µs on CPU when every world indexed those cells again.
Sharing the index brought that to 51.9 µs on CPU and 70.3 µs on CUDA
(groups of four). The first CPU draw used 273,240 Python bytes including
wall indexing. More walls or intersections still cost memory.

## Collection storage

One bag can hold 256 references in a pool of 512 rows. Three more slots
belong to fixed owners. With four worlds the old layout wanted 1,052,696
integer cells, past its one-million-cell budget. The new layout needs 2,080
including ownership indices. A queue of pending requests works the same way.
Both four-world controls ran on CPU and CUDA.

For a comparison that also fits the original implementation, three worlds
used 789,522 then 1,560 int64 cells. Peak Python allocation for the bag
manager went from 152,398 to 153,990 bytes, measured separately with
`tracemalloc`. The extra indices cost about 1.6 KiB on the host.

| Three worlds, µs per operation | Lookup | Transfer and back | Expire and reuse | Publish counts | Snapshot |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU bag, original → revised | 3.01 → 3.37 | 47.22 → 47.32 | 376.52 → 31.20 | 785.10 → 13.07 | 91.36 → 1.17 |
| CPU queue | 3.05 → 4.03 | 47.29 → 48.42 | 374.16 → 32.77 | 772.56 → 16.38 | 89.25 → 1.24 |
| CUDA bag | 9.80 → 10.07 | 171.86 → 175.39 | 79.71 → 79.50 | 37.33 → 34.41 | 9.97 → 3.80 |
| CUDA queue | 9.71 → 9.92 | 171.50 → 173.60 | 78.66 → 81.29 | 37.35 → 36.30 | 9.95 → 3.98 |

Medians over ten groups of twenty operations, one CPU thread or an RTX
4060 Ti. Storage and CPU publication are the material improvements here.
Lookups and transfers can cost slightly more.

### Splitting a collection

The [capacity review](../../tests/test_townlet/unit/universe/test_resource_limits.py)
also tried 257 one-slot collections alongside the three original slots.
This took the same 2,080 integers across four worlds. An old limit on
the number of declarations had rejected that layout. Both CPU and CUDA
now accept it, a catalogue with 201 types sharing 50 rows and a level
with 101 offers. The compiler and trainer flag the cost.

The [resource checks](../../docs/config-schemas/declarations.md#resource-estimates)
first applied a budget of one million entries to each name index and
each field. The exit check removed both. A launch now adds up the storage
its level declares and compares it with the memory its device has free.
A refusal names the largest entries, their shapes and their declarations.

## What retaining the payment costs

A replay row adds four float32 values per term, one per entry potential
and nine shared values. At 1,024 retained rows, three ordinary terms take
84 KiB extra and 32 take 548 KiB. Sequence length changes the work per
sample. It does not duplicate those stored rows.

The control has 16 observation values and four actions. Every uniform
sample contains 64 loss positions. Sequential replay holds 16 episodes of
64 steps each and requests complete windows. Each entry below is the median
of nine measurements after two warmups in milliseconds. Saving includes
serialising the entire replay to memory. Restore reads and checks those
bytes. CUDA timings include synchronisation.

| Terms | Window | Replay file, bytes | CPU sample / save / restore | RTX 4060 Ti sample / save / restore |
| ---: | --- | ---: | --- | --- |
| 3 | Flat | 239,181 | 0.30 / 0.23 / 1.04 | 0.88 / 0.38 / 1.26 |
| 3 | 4 | 283,487 | 1.14 / 2.00 / 11.55 | 2.22 / 3.15 / 12.59 |
| 3 | 16 | 283,487 | 0.96 / 2.17 / 11.58 | 1.71 / 3.54 / 13.01 |
| 32 | Flat | 714,701 | 0.31 / 0.34 / 1.85 | 0.88 / 0.54 / 2.08 |
| 32 | 4 | 759,135 | 1.18 / 2.18 / 14.58 | 2.22 / 3.30 / 16.53 |
| 32 | 16 | 759,135 | 0.89 / 2.20 / 14.84 | 1.67 / 3.40 / 16.60 |

## Retaining a boundary and publishing a save

A one-world `terminal_goal` run with seed 42, dropout 0.5 and a save every
five episodes made 20 transitions and 13 learner updates on each device.
Six captures previously copied 0 + 4 + 8 + 12 + 16 + 20 rows. Flat uniform
replay now copies the 20 new rows into independent blocks, reducing capture
traffic from 9,420 to 3,140 bytes. Publishing the final save also assembles
3,140 bytes in physical ring order. Other replay policies retain full
snapshots. These counts exclude the network and optimiser.

| Median total for the run, ms | Six captures, before → after | Two publications, before → after |
| --- | ---: | ---: |
| CPU | 26.50 → 25.60 | 6.08 → 6.15 |
| RTX 4060 Ti | 37.53 → 36.71 | 7.40 → 7.60 |

Three repeats after warmup with the same reward evidence on both sides show
a clear reduction in copying. The timing differences are small.

## Policy work after worlds finish

The [policy row control](../../tests/test_townlet/performance/test_policy_rows.py)
uses the episode lanes pack, seed 42, 32 worlds, a cap of 33 and replay
minimum 1,025. A prescribed legal action follows the real selection in
each active world. No Q update is due in these three workloads. Leave the
short, dense and mixed cases in separate processes for independent memory
readings. For example, at the repository root on Linux run

```bash
for schedule in short dense mixed
do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    uv run python -m pytest -q -s -o addopts= -p no:cacheprovider \
      "tests/test_townlet/performance/test_policy_rows.py::test_active_rows[$schedule]"
done
```

Use `CUDA_VISIBLE_DEVICES=''` for the CPU and one visible device for CUDA.
The table reports medians of three runs after one warmup. Step time sums
the synchronised `step_population` calls including selection control,
simulation, curiosity and replay. It excludes reset, episode publication
and saving. Memory on the AMD Ryzen 9 7900X3D is process peak RSS in KiB,
including Python, test fixtures and setup. Memory on the NVIDIA GeForce
RTX 4060 Ti is peak PyTorch device allocation in bytes during the final
run after output admission. These memory readings have different scopes.

| Endings | Vector ticks | Decisions | Policy rows | CPU ms | CPU KiB | CUDA ms | CUDA bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All on tick 1 | 1 | 32 | 32 | 49.26 | 900,468 | 62.10 | 110,498,816 |
| All on tick 32 | 32 | 1,024 | 1,024 | 565.72 | 901,148 | 1,417.06 | 111,906,816 |
| 31 on tick 1, one on tick 32 | 32 | 63 | 1,024 | 528.51 | 900,064 | 1,358.21 | 110,498,816 |

For the mixed case the test replays the same observations through the
unchanged network, then through a version gathering active rows and
scattering the results. Forward time alone went from 1.46 to 0.75 ms on
CPU and 1.21 to 3.05 ms on CUDA, medians of nine repeats after two
warmups. On both devices every one of the 31 single-world calls changed
at least one surviving score. Keep the full forward shape. A different
score can alter a close decision, and even the CPU saving was below 1 ms
in over 500 ms of step work. These timings describe this small network.

A second control lowers the replay minimum and batch size to eight. It
checks feedforward and LSTM training at 63 decisions against the original
dense calculation on each device. Selection draws, Q scores, hidden state,
sampled replay IDs, every online update, final replay and native random
state match exactly. The LSTM now uses a fixed mask for its hidden and
cell states. With one active row among 32, selecting the previous state
for inactive rows took 5.85 µs on CPU and 10.25 µs on CUDA compared with
19.42 and 112.95 µs for the old indexed copies. These are just the two
state selections, one layer of width 64, median of nine blocks of 100
calls after two warmup blocks. They do not measure a whole training
speedup.

## Verification

Local integration on `39d876df33f` with Python 3.14.10, PyTorch 2.15.0
and Node 24.15.0. The tested working files have SHA-256 prefixes
`e84ecc5d4f9ebee1` for the backend and `ac2e74b8c9b801f2` for
`frontend/`. These identify the sorted `sha256sum` listings of existing,
non-ignored source and test files, including new files. The backend
listing covers `src`, `scripts`, `tests`, `configs`, `examples`, both recovery
and configuration guide examples, `pyproject.toml`, `uv.lock` and the defaults
whitelist and ratchet files.

- The [local gate](../../CONTRIBUTING.md#the-local-gate) passed on a
  Ryzen 9 7900X3D. Ruff, Black including scripts, mypy, the defaults
  check and the generated expression reference passed. The compiler
  accepted 58 shipped packs and refused the three intentional failures.
  Schoolyard and transaction alerts also passed separately.
- CPU with branch coverage enabled had 16,420 passes, 326 skips and
  92% coverage. The CUDA suite passed 2,281 tests with both RTX 4060 Ti
  cards visible, including the eight replay cases that require two devices.
  All five separate timing tests passed on CPU and CUDA. An earlier
  focused run passed 183 tests across the three changes.
- The viewer passed 69 Vitest tests and built for production. The 123
  Python checks in suites that reference the viewer passed again after
  the final layout changes. In Chromium, checkpoint play and recording
  playback showed the declared clock, the seven-step shift and the
  32-step aspatial stream. The last shift frame identified decision
  tick 6, Job, `shift_end`, the payment of 2 and zero savers.
- The [Dispatch comparison](../../docs/config-schemas/comparison.md#try-the-dispatch-experiment)
  returned 1 and 0 across four pairs of observations. Each arm had one
  training seed. This tests the reporting path. More plays of these
  policies cannot establish a difference across training seeds.
- The [short training run](../../docs/config-schemas/run.md#launch-overrides)
  with seed 7 on CPU retained 836 transitions in 195 vector ticks over
  two episodes. Replay required 1,000 transitions, so it made zero
  updates. The log, database and checkpoint agreed. Two evaluations of
  that checkpoint with seed 77 and an eight-tick cap produced identical
  reports, including the reason learning had yet to start.
- **Partial 200-episode CUDA check.** An earlier process stopped after 106
  batches before its first scheduled save. The retry started from seed 7
  with the same pack and used shorter episode limits to publish verified
  saves. All eight worlds matched the first run through episode 85,
  including the restart from 65 and eviction in full replay. No result
  past that point is recorded here.
- In the [README transfer](../../README.md#transfer-a-policy), the
  recipient started with all 23 inherited tensors equal to the donor.
  All 23 changed during 13 updates over 61 transitions. Both CPU and CUDA
  runs preserved the donor checkpoint byte for byte. These checks cover
  continued training inside Hamlet. An external game handoff remains open.

### Limits of these checks

Exact comparisons use the same device and experiment. Grid reach and
visibility can distinguish cells that coincide after normalisation to a
float32 policy input. Very large experiments still have to fit their
[declared and technical budgets](../../docs/config-schemas/declarations.md#resource-estimates).
A successful 100-axis run establishes that one configuration fits.

[Curriculum control](recovery-exit.md#7-restore-lost-training-controls) and
[spectator work](recovery-exit.md#8-let-a-spectator-see-what-happened)
were open when these checks ran. Both were built on 22 December. Checkpoint
play runs a separate simulation. A recording
can include more data than its visible fields. Do not distribute it as
a restricted view. `one_of` has since closed the
[sparse membership gap](first-three-repairs.md#an-editable-set-of-sparse-codes).
The [recovery exit check](recovery-exit.md#what-the-exit-check-found) has since
found more to correct.
