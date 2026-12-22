# Hamlet’s Python and PyTorch upgrade

**Engineering report · 20 December 2026 · For the work after 0.2.1**

**Proposal, not adopted.** Hamlet still runs on [Python 3.14](../../.python-version)
and [PyTorch 2.15](../../uv.lock). Links to source lines refer to the
investigated commit `84cee601d48`. The current files may have moved on.

**The proposal is to target standard CPython 3.15.3 and PyTorch 2.16.0.**
Start from the current `main`, which now includes 0.2.1 and the recovery work. First qualify
the new runtime with Hamlet’s existing execution order. Then give the
compiler responsibility for grouping repeated work. The most promising
first change is to evaluate independent VFS expressions from a single
phase snapshot together. The largest measured savings came from changing
the work submitted to PyTorch. Installing a newer wheel alone gave
much smaller differences.

**Owner decision on compatibility.** Hamlet is still defining its scope.
The post-0.2.1 upgrade can make a clean break. Start fresh experiments
on the new stack. There is no requirement to maintain the old runtime,
migrate old artifacts or reproduce 0.2.1 training trajectories. Exact
replay and resume still matter within the new execution conditions.

| Decision | Recommendation | Reason |
| --- | --- | --- |
| Python | Move development, CI and the minimum Python version directly to 3.15. | Use one language target and the new profiling tools throughout recovery. |
| PyTorch | Move the minimum to 2.16 and refresh the lock with the Python upgrade. | The combined stack passed the focused CPU and CUDA checks. |
| First optimisation | Group pure VFS work in ordinary PyTorch. Preserve the current write path. | The four-rule probe was about 6.4 times faster before introducing a graph compiler and matched all tested writes. |
| Where to compile | Prepare specific, frequently used tensor functions. Keep ordinary batched execution for shared policies unless measurement favours another method. | The compiled rules were fastest. The shared model was fastest in ordinary batched execution. |
| Checkpoints | Start a new checkpoint version and reject obsolete inputs clearly. | A successful load across versions can silently change training. All four same-stack cases on the candidate matched their uninterrupted references. |

The investigation used `release-0.2.1` at `84cee601d48` and disposable
copies on Linux x86-64. This report makes recommendations for the
[recovery work](../../openspec/recovery/README.md). The [comparison with the
integrated release](../../GAP_ANALYSIS.md) has since been made. The [batching design](../../openspec/recovery/compiler-directed-batching.md)
works through the compiler, Schoolyard examples, numerical checks and
learning rules in detail.

Jump to [test coverage](#what-the-trial-established),
[checkpoint results](#can-a-run-continue-across-the-upgrade),
[GPU timings](#results-on-the-proposed-runtime),
[recovery examples](#what-the-recovery-requirements-imply)
or [delivery sequence](#recommended-delivery-sequence).

## What changes in the toolchain

The checkout’s [Python selection](../../.python-version) is 3.14. The local
environment ran CPython 3.14.10. [Project metadata](../../pyproject.toml)
allows Python 3.14 or later and PyTorch 2.15 or later below 3.
The [lock](../../uv.lock) selects 2.15.0. Black, Ruff, mypy, the classifier
and all four [CI workflows](../../.github/workflows/) name Python 3.14.
The source currently calls ordinary PyTorch operations. No production
call to `torch.compile` was found in `src/townlet/`.

At the time of investigation [Python’s release list](https://www.python.org/downloads/)
shows 3.15.3 as the latest stable release and 3.14.11 as the latest
3.14 patch. Its maintenance schedule runs through October 2031 for
3.15 and October 2030 for 3.14. [PyTorch’s release](https://github.com/pytorch/pytorch/releases/tag/v2.16.0)
and [wheel inventory](https://pypi.org/project/torch/2.16.0/#files)
include 2.16.0 for standard CPython 3.15 on this host. Check the patch
releases and platform wheels again when the integrated release lands.

### Python 3.15 in Hamlet

| Opportunity | Where to try it | How to decide |
| --- | --- | --- |
| Built-in sampling profiler | Pack discovery, expression evaluation, training dispatch and recording | Use CPU and wall-time profiles to distinguish work on the host from waiting on the device. Correlate with PyTorch traces. |
| Explicit lazy imports | [Universe CLI](../../src/townlet/universe/__main__.py) and optional recording or viewer paths | Measure a new process for help, validation and the first real call. Keep registration and validation predictable. A delayed required import can turn an early error into a failed run. |
| Immutable mappings | [Source origins](../../src/townlet/universe/declarations.py), [token metadata](../../src/townlet/universe/dto/token_spec.py) and [level summaries](../../src/townlet/universe/dto/level_summary.py) | A built-in `frozendict` can simplify selected immutable snapshots. Check nested values, equality, copying, pickle, MessagePack and canonical hashes before any change. A live view and a frozen snapshot have different semantics. |
| UTF-8 by default | Authored YAML, source diagnostics, generated references and recordings | Test non-ASCII identifiers where permitted, labels and paths with a non-UTF-8 locale. Preserve declared encodings and canonical bytes. |

These are [Python 3.15 features](https://docs.python.org/3.15/whatsnew/3.15.html).
The [profiler](https://docs.python.org/3.15/library/profiling.sampling.html)
can be used without changing application source. For example,
in a prepared 3.15 environment, profile the CLI and then a short run
in a disposable working directory.

```bash
python -m profiling.sampling run --mode cpu -m townlet.universe validate configs/reference/dispatch_a
python -m profiling.sampling run --mode wall scripts/run_demo.py \
  --config configs/default_curriculum --level L0_0_minimal --episodes 10
```

The first command worked here where the process could sample its child.
One run reported 21.8 ms inside validation and 1.31 seconds of sampling
for the process. Imports and garbage collection were visible in the
profile. The profiler reported sampling errors too. This gives a reason
to time process startup separately. Use unprofiled runs for comparisons.

Use the standard interpreter for the upgrade. Evaluate free threading,
the experimental JIT and changes to multiprocessing in separate trials
only when profiles identify a reason. Native extensions, global random
state, lock ownership and device scheduling all complicate a concurrency
change. Once the upgrade lands, shared sources can use 3.15 features.

### PyTorch 2.16 in Hamlet

The [2.16 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.16.0)
identify three changes with direct consequences.

1. **Coverage before launch.** The prototype `torch.compiler.precompile`
   can capture several guarded variants across calls with `DynamoTracer`.
   The compiler knows many capacities in advance. Use them to exercise
   the permitted shapes, inspect coverage and test reload with compilation
   disabled. Keep this optional while the interface is a prototype.
2. **Small GPU operations.** Test short-row gathers, scans and
   normalisation against actual token, target and replay layouts.
   Determine whether memory movement or dispatch dominates. Ordinary
   batching, `torch.func`, `vmap` and `torch.compile` already predate
   2.16. Their value depends on the work Hamlet supplies.
3. **Numerical changes.** A CUDA dropout fix can change seeded masks.
   Inductor’s small CUDA `topk` optimisation can return ties in a
   different order. Check [dropout in encoders and recurrent stacks](../../src/townlet/agent/networks.py#L314-L355)
   and preserve declared tie order in any future selection kernel.
   Do not introduce a change of precision or approximation in the
   runtime upgrade.

The targeted candidate lock changed six package versions. Keep that
small change visible in review. The local NVIDIA driver was 595.112.07.
Both PyTorch builds reported CUDA 13.2.

| Package | Baseline | Candidate |
| --- | --- | --- |
| `torch` | 2.15.0 | 2.16.0 |
| `nvidia-cublas` | 13.4.1.3 | 13.4.3.11 |
| `nvidia-cudnn-cu13` | 9.26.0.51 | 9.28.1.4 |
| `nvidia-cusparselt-cu13` | 0.8.1 | 0.8.1.post1 |
| `nvidia-nccl-cu13` | 2.30.7 | 2.32.3 |
| `nvidia-nvshmem-cu13` | 3.7.2 | 3.8.0 |

## What the trial established

| Stack | Python | PyTorch | Purpose |
| --- | --- | --- | --- |
| A | 3.14.10 | 2.15.0+cu132 | Checkout baseline |
| B | 3.14.10 | 2.16.0+cu132 | Change PyTorch and its dependency set |
| C | 3.15.3 | 2.16.0+cu132 | Change Python with the B lock |

The proposed combination ran on CPU and CUDA. Local `uv` 0.13.8 could
not fetch 3.15.3 from its embedded downloads. A temporary 0.14.0 could.
In scratch, a locked sync for C with both extras and `--no-install-project`
installed 92 packages. The probes imported Hamlet from `src/`. I then
ran the full locked editable install, imported Townlet 0.2.1 without
`PYTHONPATH`, round-tripped a payload through LZ4 and validated
`configs/reference/dispatch_a` with that installation.

- **Source builds.** `lz4==4.4.5` built locally for 3.15. A machine
  without the build toolchain can fail at installation. Check a clean CI
  host and the intended user platforms before raising the minimum.
- **CUDA.** The Linux dependency on `cuda-bindings` is conditional on
  Python below 3.15 in both locks. CUDA tensor execution and Inductor
  worked on C without that package. Test the actual CUDA paths used
  by Hamlet on each deployment host.
- **Compilation.** [All 61 pack checks](../../scripts/validate_compiler_cli.py)
  passed on C, including three expected rejection fixtures. The
  generated expression reference was current for 72 functions.
- **Tooling.** mypy reported no issues in 236 files at both the 3.14
  and 3.15 targets on C, with notes about untyped bodies. The defaults
  lint reported an existing `ASG002` at [token_spec.py line 956](../../src/townlet/universe/dto/token_spec.py#L954-L957)
  on **all three** stacks. The expression chooses the position of a
  derived token field. Recheck it on the merge before attributing
  anything to the upgrade. No whitelist or ratchet was changed.
- **Focused CPU tests.** 328 passed and four skipped on C with CUDA
  hidden. The selection covered phase commits and expression errors,
  world isolation, seed determinism, private curiosity, learning,
  checkpoint continuation, compiler cache, token parity and meter
  payloads. This was a subset of the repository suite.
- **CUDA host.** 11 tests passed on C with one GPU visible, drawn from
  [training](../../tests/test_townlet/integration/test_cuda_training.py),
  [determinism](../../tests/test_townlet/integration/test_determinism.py)
  and [reset and resume](../../tests/test_townlet/regressions/bac/test_reset_draw_resume.py).
  They include repeated flat and recurrent training in fresh processes.
  Some tests also appear in the CPU selection.

### Did the interpreter make the compiler faster?

For [the five-level curriculum](../../configs/default_curriculum/), the five
checked identities in every level matched across A, B and C. These were
`token_type_schema_hash`, `layout_hash`, `transition_graph_hash`,
`brain_hash` and `learner_hash`. Each also matched on fresh compilation
and cache load within the same environment.

| Median of seven calls per method, ms | A | B | C |
| --- | ---: | ---: | ---: |
| Fresh compile, cache disabled | 147.30 | 151.76 | 142.83 |
| Validated cache hit | 193.51 | 188.33 | 187.99 |

The process imported the modules first, prepared an artifact, then
alternated which method ran first. A supposed hit that re-entered
artifact emission would fail the probe. Fresh times exclude writing the
artifact. Cache hits include [declaration discovery](../../src/townlet/universe/compiler.py#L152-L181)
and [schedule reconstruction](../../src/townlet/universe/compiled.py#L828-L840).
Hits cost more than fresh compilation on this pack. The small differences
between stacks do not establish a general Python speedup. Profile larger
packs before optimising loading. Preserve validation and spend the
engineering effort first on work repeated every tick.

### Can a run continue across the upgrade?

**An old checkpoint can load and still change the experiment.** The
cross-version comparisons below are diagnostic evidence only. The
acceptance check for the upgrade is C → C on each device. The probes used
the existing eager runner and [the interrupted-training fixture](../../tests/test_townlet/regressions/bac/test_reset_draw_resume.py#L36-L151).

For each comparison, one process ran eight batch episodes uninterrupted
and also stopped a second run after four. The two runs agreed through
the cut. A new process resumed the second run from the same directory.
Each run used two worlds, up to five ticks per episode, one host thread
and either a feedforward policy with uniform replay or an LSTM with
prioritised replay. Both had dropout disabled. The reference cases ran
40 and 39 ticks with 19 and 17 updates respectively. Each continuation
covered 20 ticks.

The comparison checked actions, positions, layout, observations, rewards,
episode starts, update counts, exploration epsilon and final online and
target model tensors. Tensor comparisons used the raw bytes. The table
identifies each deviation from the uninterrupted run on the starting
stack. “Match” covers these fields only.

| Start → resume | CPU feedforward | CPU recurrent | CUDA feedforward | CUDA recurrent |
| --- | --- | --- | --- | --- |
| A → A | Match | Match | Match | Match |
| A → B | Rewards and weights | Weights | Match | Weights |
| A → C | Rewards and weights | Weights | Match | Weights |
| B → C | Match | Match | Match | Match |
| C → C | Match | Match | Match | Match |

The CPU feedforward reward tensors changed on the 26th and 34th calls
to `step`, counting from one. Actions agreed throughout these short
trials. Where weights differed, both online and target tensors changed,
with a maximum absolute difference of about 1.49 × 10⁻⁸. Changing
the PyTorch stack alone reproduced the observed differences. Switching
the Python environment under the same 2.16 lock preserved every checked
result here, including with the different native dependency selection. This
comparison does not isolate a specific kernel or library. A small
discrepancy can grow over training or break an action tie.

Separately, on 3.14.10, two calls to CUDA dropout at probability 0.05
followed by a uniform draw agreed between A and B for eight FP32 matrix
sizes with 64 columns. The resulting generator states agreed too. The
release note still warrants testing real nonzero-dropout training,
including [an existing pack](../../configs/simple/brain.yaml). These small
dropout examples cannot explain the zero-dropout continuation results.

### Starting a new run after the upgrade

1. Use fresh output directories. Advance the [checkpoint format version](../../src/townlet/training/checkpoint_utils.py#L88)
   and use the [existing version check](../../src/townlet/training/checkpoint_utils.py#L219-L222)
   to reject older checkpoints before modifying run data. Tell the author
   to start a new run. Leave existing files untouched. Skip migration
   tools, fallback readers and legacy CI jobs.
2. For new runs, record the execution choices that affect replay. Preserve
   [native generator state](../../src/townlet/training/native_rng.py#L51-L85),
   per-world draw identity and the selected batching plan. Compare
   interrupted and uninterrupted training on the same stack and device.
3. Exercise [parameter transfer](../../src/townlet/training/transfer.py) using
   newly produced weights and the level’s encoder, token and semantic
   checks. [External training and export](../architecture/EXPORT.md#scope)
   have their own contract. A compiled function cache cannot supply it.

The [compiler cache fingerprint](../../src/townlet/universe/compiler.py#L726-L752)
already includes Python and PyTorch. Expect a new cache on upgrade.
This is separate from the checkpoint decision. PyTorch documents the
[limits of reproducibility across releases and platforms](https://docs.pytorch.org/docs/2.16/notes/randomness.html).

## How the upgrade supports compiler-directed batching

The [recovery design](../../openspec/recovery/design-review.md#standing-guidance-for-new-capabilities)
lets an author change an experiment with ordinary VFS definitions.
It also favours spending more time compiling to save work at every tick.
That division fits PyTorch 2.16 well. Hamlet can decide **which calls
may run together, which may read the same weights and which may reuse
one result**. PyTorch can optimise the resulting tensor operations.
It cannot infer an author’s permission, timing or learning rules.

### Results on the proposed runtime

These measurements use **C** on an RTX 4060 Ti. The
[detailed design](../../openspec/recovery/compiler-directed-batching.md#what-ran-on-the-gpu)
also gives the controlled A and B comparisons and method. The probes
used FP32 inference, a single host thread, seeded inputs and the real
compiled L1 dimensions. Each entry is the median time per call across
nine warmed blocks, synchronised at their boundaries. Setup, compilation
and model construction are outside the table.

| Work, µs | Reference | Grouped eager | Grouped with Inductor | Recommendation |
| --- | ---: | ---: | ---: | --- |
| Four VFS rules across eight worlds, through candidate writes and status | 910.40 | 143.24 | 52.44 | Start here. Keep the existing commit order and validate rounding. |
| One Q network on 48 synthetic inputs | 1,623.98 | 39.93 | 75.76 | One ordinary matrix batch. The reference ran 48 separate calls. |
| Eight private curiosity model pairs, raw feature error only | 701.37 | 541.27 | 105.19 | Investigate after establishing private-state and numerical guarantees. |

These ratios describe individual regions. They exclude the rest of a
tick, learning, recording and startup. The shared-model probe used
untrained weights. It does not demonstrate a working 48-agent simulation.
The curiosity probe excluded refreshing the stacked models, normalising
rewards and publishing receipts. No end-to-end training speedup has
been measured.

**Why the first change should be ordinary grouped VFS.** Four current
[after-tick rules](../../configs/default_curriculum/rules.yaml#L73-L98)
have three distinct shortfall calculations. Read the three values at
phase entry, calculate three ratios in parallel, gather four uses, apply
each rule’s coefficient and mask, and report faults against their
original sites. Keep the [additive fold](../../src/townlet/vfs/vtc.py#L292-L357)
and bounds checks. This removes repeated work across rules on top of
the existing world batch. Implement the pattern over typed operations
so a different pack can use it without changing the engine.

**Why compilation needs an explicit numerical check.** On B the default
compiled calculation changed 132 of 1,024 candidate values, including
23 selected writes. In a second test with values near the lower bound,
46 of 1,536 cells differed after the real commit and clamp. Ordinary
grouping matched both tests. The internal Inductor option
`eager_numerics.division_rounding=True` also matched both tests on B
and C. This option was used for the table. It is a narrow experimental
result. Require exact tests for every new expression family. Reject
an optimisation that silently changes the world.

**Why row assignment belongs to the compiler.** On C, changing from 48
individual calls to one eager matrix changed 374 of 480 FP32 scores.
All 48 raw argmax indices agreed. The probe excluded legality, filters
and exploration. Qualify a fixed batch for a new experiment separately
from any claim that it reproduces an existing execution path.

With identical inputs for the first nine workers, resizing the eager policy call from 48 to
nine changed 72 of 90 scores on C. Compiled execution changed 74. Keeping
48 slots and padding the other 39 rows preserved all 90 in the compiled
probe. This addresses changes in batch size only. Use stable layouts
across independent worlds. Prove that padding
has no effect on statistics, memory, gradients or random streams.
On C, compiled private curiosity changed 123 of 256 raw errors compared with
the loop. A faster calculation that changes rewards cannot be substituted
silently. See [PyTorch’s numerical accuracy guidance](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html#batched-computations-or-slice-computations).

**What 2.16 added that we exercised.** On both B and C, a pure function
for the four rules was captured for 8 and 48 independent worlds in
one frame with two guarded variants and no graph breaks. In a new
process with separate compiler caches, `precompile.no_compilation()`
replayed both shapes exactly against eager and refused an unseen
nine-world input. Use this capability to discover missing cases before
launch. Keep executable caches local and trusted. Make an explicit
choice at preparation time for unsupported shapes. Recompiling in the
middle of a long experiment can introduce cost and numerical changes.

### What the recovery requirements imply

| Requirement being rebuilt | What the compiler can prepare | What must survive |
| --- | --- | --- |
| [Four input views and memory controls](../../openspec/recovery/bac-review.md#which-evidence-reaches-each-part-of-the-brain) | Compile the conditions and per-recipient transformations. Batch compatible model inputs. | A hidden observation, a cleared record, a reader’s masked view and an unused storage row have different meanings. Reject invalid outputs before launch where possible. Preserve a source-level stack trace on runtime failure. |
| [Two copies with different reset rules](../../openspec/recovery/schoolyard.md#two-rivals-return-for-another-episode) | Gather recurrent state by continuing worker and brain copy. Apply a separate reset choice per row. | Retain only the declared history across episodes and restore it on resume. Reused slots confer no identity. Held-out runs start clean. The choice of [earlier context for replay](../../openspec/recovery/bac-review.md#can-an-earlier-episode-supply-learning-context) is separate. |
| [48 workers in one world](../../openspec/recovery/schoolyard.md#48-brains-one-world) | For the given contacts, bind 96 directed entries instead of inspecting 2,256 non-self pairs. The example needs at most 288 pending deliveries after draining arrivals and admitting sends. | Preserve individual histories, joint choices, the original sender, simultaneous arrivals and one winner for every dependent effect of a contest. |
| [World models for practice and play](../../openspec/recovery/schoolyard.md#nine-workers-using-world-models-for-training-and-play) | Batch candidate sequences at the same depth. Six planners with four sequences and six steps can require 144 predicted transitions in six rounds. | Keep candidate state and draws separate from live state. Permit learned and authored sources independently. Keep confidence and belief optional where declared. |
| [Teaching two components differently](../../openspec/recovery/schoolyard.md#two-copies-of-c-with-different-teaching-weights) | Reuse compatible predictions from one pre-update snapshot. Route weighted gradients only into authorised components. | A loss can train the decision model strongly and the predictor weakly or never. Keep per-example VFS weights distinct from replay correction. Maintain learner-specific optimizer state and clipping. |
| [Determinism within a seed](../../openspec/recovery/design-review.md#determinism-within-a-seed) | Resolve draw sites, identities, phase versions and bounds before execution. | Replaying a decision reproduces its draw. Current error may change its later teaching weight. Moving a row never changes the draw’s owner. |

Check every VFS output, including replacement values and teaching
weights, against its recipient’s type, shape, bounds, allowed values
and treatment of absence. Reject reachable violations at compile time
wherever possible. Halt on any runtime mismatch before publishing the
invalid result. Show the original inputs, expression, recipient,
expected values, actual result and stack trace.

If a representation forces an all-pairs scan where the author declared
only two contacts, address the [primitive gap](../../openspec/recovery/design-review.md#when-a-primitive-is-missing).
Bring the measured cost and the consequences for each audience to the
owner before changing what people can build.
Do not silently reduce workers, histories, forecasts or objectives.

## Recommended delivery sequence

| Order | Change | Evidence needed to proceed |
| --- | --- | --- |
| 1 | Start from the current `main`. Record the actual source revision and representative timings. | Identify inherited failures, including the defaults check above. |
| 2 | Upgrade both together. Set `requires-python = ">=3.15"`, `torch>=2.16,<3`, the interpreter selection, classifier, Black, Ruff, mypy, workflows and setup guidance. Refresh the lock and advance the checkpoint version. | Review the dependency delta. Confirm a fresh locked install with all extras and clear rejection of obsolete checkpoints. |
| 3 | Establish the new baseline with unchanged scheduling and fresh runs. | Run the full gate, CUDA, recording, same-seed and same-stack interruption checks. Confirm the interpreter selected by `uv`. |
| 4 | Add an explanation of the proposed work to `inspect`, then implement one same-phase group with ordinary tensor operations. | Show repeated reads, operations, storage, sequential rounds, split reasons and expected host checks. Verify a second unrelated pack. Compare exact values, faults, commits and full tick cost. |
| 5 | Qualify selected compiled functions, shared models and later private model groups. | Compare all required shapes, guard failures, launch latency, peak memory, warm throughput and replay. Retain only improvements that preserve the intended experiment. |

Select Python 3.15 consistently in [the project selection](../../.python-version),
[Tests](../../.github/workflows/tests.yml), [Lint](../../.github/workflows/lint.yml),
[Config Validation](../../.github/workflows/config-validation.yml) and
[Full Test Suite](../../.github/workflows/full-tests.yml). Use `--locked` in
CI. Update [README](../../README.md) and [CONTRIBUTING](../../CONTRIBUTING.md).

### Optional reproduction of the original investigation

Only use this comparison to investigate a difference between stacks.
It is outside the upgrade gate. Run in a **disposable copy** of
`84cee601d48` with its original metadata. These commands change its
lock. Use a `uv` release that knows the required interpreters.

```bash
UV_PROJECT_ENVIRONMENT=.baseline uv sync --locked --all-extras --python 3.14.10
uv lock --upgrade-package torch==2.16.0 --python 3.14.10
UV_PROJECT_ENVIRONMENT=.torch216 uv sync --locked --all-extras --python 3.14.10
UV_PROJECT_ENVIRONMENT=.candidate uv sync --locked --all-extras --python 3.15.3
.candidate/bin/python -c 'import sys, torch; print(sys.version, torch.__version__, torch.version.cuda)'
.candidate/bin/python scripts/validate_compiler_cli.py
```

The companion archive `hamlet-upgrade-probes.zip` contains the
measurement scripts, JSON results and `PROBES.md`. It is not in this
repository. After extracting it into that disposable copy, the following runs the continuation
matrix with the environments above. Select the same GPU for the two
processes in each comparison. Use fresh output directories each time.

```bash
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
A="$PWD/.baseline/bin/python"
B="$PWD/.torch216/bin/python"
C="$PWD/.candidate/bin/python"
CUDA_VISIBLE_DEVICES= "$C" matrix.py fresh-cpu "$A" "$B" "$C"
CUDA_VISIBLE_DEVICES=0 "$C" matrix.py fresh-cuda "$A" "$B" "$C"
```

To reproduce the comparison from the repository alone, use
`_run` from [the reset fixture](../../tests/test_townlet/regressions/bac/test_reset_draw_resume.py#L76-L151)
in each process. The starting interpreter runs a full reference and a
second job with `stop_after=CUT` under separate roots. Save the tick
records, final state and length of the interrupted prefix. In the
receiving interpreter call `_run` again on the interrupted root with
`stop_after=None`. Compare its ticks against the reference suffix and
its model tensors against the uninterrupted final tensors. Do this for
`feedforward-uniform` and `recurrent-per` with a fresh root per case.

### Acceptance on the new stack

- Apply [the full local gate](../../CONTRIBUTING.md#the-local-gate) on the
  resulting tree and [the CUDA checks](../../CONTRIBUTING.md#cuda) on real
  hardware. Run the quick start, live viewer, recording playback,
  checkpoint admission, transfer and restart paths. Check that a refused
  launch leaves the original outputs unchanged apart from lock files.
- For independent worlds, perturb world zero while holding peers’ actions
  and local history fixed. Compare every other world’s simulation state
  and draws bitwise. In [private curiosity mode](../../openspec/recovery/bac-review.md#preserve-private-and-shared-curiosity--br2-ex2-ex3)
  also compare novelty and total reward bitwise while the predictors
  learn. Shared curiosity can intentionally change a bonus. Test learning
  through shared parameters separately. With fixed policies and identical
  inputs check decisions and memories. Require the same outcomes after interruption
  as in an uninterrupted run under each supported set of conditions.
- Compare cold startup, warm ticks and learner updates per second,
  time to a fixed training budget, peak RAM and VRAM, output costs and
  how often graphs recompile. Include a tiny pack, the full curriculum
  and a pack with many independent rules. Run with and without recording.
  Inspect training quality separately from throughput.
- If a kernel changes the experiment, keep the qualified method on the
  new stack and diagnose the first differing result against that baseline.

The upgrade can proceed independently of unresolved authoring choices.
Before implementing learning groups, settle which learners span worlds,
what happens to a teaching relationship on reassignment, and how
per-component objective weights are normalised. The [worked gradient
example](../../openspec/recovery/compiler-directed-batching.md#one-forward-evaluation-can-need-two-different-backward-passes)
shows why those choices affect results.
