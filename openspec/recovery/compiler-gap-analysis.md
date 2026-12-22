# Compiler gap analysis

**20 December 2026 · [0.2.1 on main](README.md#two-streams-of-work) · `9febd1e72c8`**
· [Design review](compiler-review.md) · [Audience effects](compiler-audience-matrix.md) · [All findings](GAP_ANALYSIS.md)

**A filename changed what the worker did.** Moving one declaration
later in the file list switched the first interaction from Job to Bed.
The compiler recorded a different layout. The author had edited no rule.

| Author’s question | [Implementation status](openspec-guide.md#how-to-record-gaps) at the merge | Map |
| --- | --- | --- |
| [Can I reorganise my pack?](#a-rename-changed-the-experiment) | **Divergent** · Within a scope, sorting files can decide placement and action results. | AU2–3, WO4, EX3 |
| [Can I run what someone sent me?](#running-without-the-original-pack) | **Partial** · Two levels ran from one detached artifact through the engine. The normal launcher refuses a file. | AU5, EX3, TR1 |
| [Can I remix a published experiment?](#what-remains-to-build) | **Missing** · A recipient has no supported way to save an editable fork that identifies its fixed original. [Presentation settings](#a-display-change-without-a-change-of-world) already survive a reload. | AU1–2, AU5, OB5 |
| [Can I trust the saved identity?](#one-identity-two-views) | **Divergent** · Editing nested settings in memory changed observations without changing the stored identities. | AU3, AU5, AG3, TR1 |
| [Can I tell what changed?](#what-changed-between-copies) | **Partial** · Report and progress edits have different effects. Reuse still depends on local paths and timestamps. | AU3, AU5, TR1–3 |
| [Can I fix a mistake without Python?](#what-the-editor-can-explain) | **Partial** · Declarations, symbols and source errors are available. Some inputs disagree with the schema. Starter expansion is **missing**. | AU1–4 |
| [Will I hear about a problem in time?](#what-the-compiler-could-have-told-me) | **Partial** · Clipping that hides balances above 50 surfaces only in a sample check. | AU4, AU7, OB2 |
| [Will the learner get a training update?](#one-episode-with-no-learning) | **Partial** · The compiler catches an insufficient upper bound. A guaranteed early finish escaped that check. | AU4–5, BR2, EX4 |
| [Can I change the lesson while training?](#what-remains-to-build) | **Missing** · A compiled curriculum with an input for new demonstrations and a recorded manual stage. | EX4–5, BR8, TR1 |

[Owner decisions](compiler-review.md#decisions-from-this-review) describe the
approved target. Specific repairs below are recommendations. These findings
do not set [recovery exit criteria](README.md#where-recovery-ends).

**Where I would start.** Reproduce the rename and the in-memory edit
before extending the launcher. Both change what a single worker can do
or see. Anyone comparing an original and a fork needs to know which
changes affected play. I found earlier plans for sharing, without
evidence that the full publishing and remixing workflow once worked.

## A rename changed the experiment

In a copy of [Schoolyard](../../examples/schoolyard/README.md), move the
`affordances` declaration out of `world.yaml`. Put Job and Bed in
separate complete fragments under `levels/L0/`, repeating the version
and empty traits. Keep the worker, actions and seed 42 fixed. Repeat
the trial in an aspatial copy with no arena.

| Filenames in sorted order | Spatial Job | Spatial Bed | First aspatial INTERACT | Money | Tiredness |
| --- | --- | --- | --- | ---: | ---: |
| `b-Job.yaml`, `c-Bed.yaml` | (4, 1) | (4, 3) | Work | 10 | 0.21 |
| `a-Job.yaml`, `c-Bed.yaml` | (4, 1) | (4, 3) | Work | 10 | 0.21 |
| `c-Bed.yaml`, `z-Job.yaml` | (4, 3) | (4, 1) | Rest | 0 | 0.01 |

The worker spawned at (3, 0) in each grid. Both renames changed the
source fingerprint. Only the second changed the effective affordance
order, layout and VFS identities. The action schema stayed fixed. The
[documented merge](../../docs/config-schemas/declarations.md#identity-fragments-and-order)
feeds [placement order](../../src/townlet/universe/validation/semantics.py#L263-L270)
and [first eligible interaction](uac-gap-analysis.md#which-target-did-the-worker-choose).
Solving target selection alone still leaves the placement change.

The [discovery code](../../src/townlet/universe/declarations.py#L104-L124)
implements deterministic traversal. The earlier decision also promised
that filenames carry no semantics
(`a800da6a:internal/docs/product/decisions/0117-files-are-transport-declarations-are-the-unit.md:20–36`).
Preserve explicit list order. Where order matters across fragments,
require a declared order or a stable binding that makes order immaterial.
Keep deterministic discovery for locating sources. Moving content
between pack and level scope is a separate, intentional edit.

**What already works.** Duplicating Job across two level fragments
raised `DECLARATION_COLLISION` at line 5 in each file. Two complete
pack-level `affordances` wrappers instead collided at the declaration
itself. The scope matters when reproducing this example.

## Running without the original pack

**Approved · Partial.** I copied L0 to L1. Replacing Bed with a missing
name in L1 prevented even an L0 launch. The compiler pointed at the
unknown entry and inconsistent placement in L1. After repair, I gave
L1 partial vision of 0.1. One compilation emitted one file containing
both levels. The launcher required a level when given the pack alone.

I copied just that file and moved the temporary source directory away.
Both levels ran through [artifact loading](../../src/townlet/universe/compiled.py#L1005-L1027)
and the [manual episode helper](../../tests/test_townlet/helpers/manual_episode.py#L61-L93).
I directed each worker to Job, using the known layout.

| Selected level | Job and Bed at reset | Result after two moves and INTERACT |
| --- | --- | --- |
| L0, global vision | Both visible | Tick 3, money 10, tiredness 0.23 |
| L1, partial vision | Both hidden | Tick 3, money 10, tiredness 0.23 |

The levels had the same brain and flat layout identities and different
level identities. These walks establish that both sets of rules survived.
They tell us nothing about a policy’s ability to find a hidden job.

**A second setting.** In a fresh Python process on the same installation,
I loaded a detached [transaction experiment](../../examples/transaction-alerts/README.md)
with its recorded source path absent. Alternating ALERT and SILENT matched
the original in all 32 readings of amount, fatigue, chosen action, reward
and terminal flag. Both runs used the same fixed choices.

**Where the user experience breaks.** [Inspect](../../src/townlet/universe/__main__.py#L355-L410)
read a detached file and correctly reported unknown source freshness.
[Normal launch](../../src/townlet/config/resolved_launch.py#L38-L56)
refused a file with `CONFIG_PATH_INVALID`. The supported public path
still starts from a directory. There is no complete expanded declaration
view or command to write an editable copy. These trials used locally
created artifacts. Cross-machine portability, full training from a
detached file and distribution of a compiled lesson remain unverified.

### A display change without a change of world

I added a [presentation declaration](../../docs/config-schemas/presentation.md)
labelling `money` as Savings with a dollar symbol and two decimals.
The reloaded artifact contained that choice. The source fingerprint
changed. The resume identity, observation, worker state and reward at
the first payday matched the plain version. Level JSON inspection did
not contain the label. This tests preservation of the declaration.
I did not test rendering in the viewer.

## One identity, two views

**Approved · Divergent.** The architecture calls the artifact frozen.
I compared an ordinary author edit with an accidental mutation a Python
tool could make through the compiler API. Each trial started a fresh
worker at the same location. The values below are identity prefixes.

| Source of settings | Vision | Targets visible | Level | Resume families |
| --- | --- | ---: | --- | --- |
| Freshly compiled L0 | Global | 2 | `60b3c3f0` | `674b9187` |
| Edit YAML and recompile | Partial, 0.1 | 0 | `e756d967` | `ce12e732` |
| Change the original object’s nested settings in memory | Partial, 0.1 | 0 | `60b3c3f0` | `674b9187` |
| Reload the original saved file | Global | 2 | `60b3c3f0` | `674b9187` |

[The level accessor](../../src/townlet/universe/compiled.py#L549-L559)
returns the stored level. Its [nested settings](../../src/townlet/config/level_config.py#L82-L98)
allowed assignment to `active_vision` and `vision_range`. The
[environment](../../src/townlet/environment/vectorized_env.py#L390-L413)
used the changed values while the [identity lookup](../../src/townlet/universe/compiled.py#L397-L409)
still read the stored hashes. The original file stayed intact.

Prevent a reader from changing a live product through a returned value.
An intentional edit must go through validation and rebuild the affected
identities. The trial demonstrates inconsistent in-memory state. It did
not exercise checkpoint admission with that state.

## What changed between copies

**Q35 · Partial.** Compile A, copy it with its cache to B and inspect
both ways. The [freshness check](../../src/townlet/universe/__main__.py#L317-L325)
answers a different question depending on the argument.

| Operation | Observed result |
| --- | --- |
| Inspect directory A | Fresh against A |
| Inspect directory B | Stale against B. The recorded root and build provenance differ. |
| Inspect the file inside B | Fresh against A, the recorded source |
| Move A away and inspect that file | Unknown source freshness |
| Compile B | Fresh against B. Same content and level identities, different provenance. |
| Advance only the modification time of B’s `world.yaml` | Stale despite unchanged content. Recompilation kept the same fingerprints. |
| Add only a comment | New source and provenance fingerprints. The checked level, brain, arena, action, layout, transition and VFS identities matched. |

The 2025 plan preferred content to timestamps
(`2f213223d81:docs/tasks/completed/TASK-004A-COMPILER-IMPLEMENTATION.md:1873–1882`).
The primary-level removal still included the resolved root in provenance
(`0fbe4290299:src/townlet/universe/compiler.py:720–743`).

The earlier [one-artifact ruling](../../docs/architecture/COMPILER.md#83-per-level-artifacts-and-issue-19-built-124)
combined two promises. Selecting the level at launch works. The
[cache key and freshness tests](../../src/townlet/universe/compiler.py#L732-L797)
still include the root, tools and a separate time check. The
[source fingerprint](../../src/townlet/universe/declarations.py#L189-L201)
includes relative paths and text. [Compiler review](compiler-review.md#what-can-be-reused)
separates reusable content, build compatibility and local origins.

### Which edits affect resume?

I changed one fact at a time and compared `resume_hash_for_level("L0")`.
This reads the compiler’s registered resume families. Full checkpoint
checks also depend on the learner, state, interface and run.

| Edit | Observed effect |
| --- | --- |
| Prefer a higher value for the reporting-only ticks measure | Measure identity changed. Resume families stayed the same. |
| Prefer a lower value for saved, the progress measure | Both measure and level identities changed. Resume families changed. |
| Move the output subdirectory | Run and resume family identities stayed the same. |
| Change training seed or episode count | Run and resume family identities changed. |
| Change the terminal payment, hidden width or saving threshold | Each changed resume families independently. |
| Add spaces and parentheses to the saving predicate | Resume families stayed the same. |

The [seed override](../../src/townlet/universe/compiled.py#L561-L589)
from 42 to 41 produced the same run and resume family identities as
authoring 41. The launch view kept the source fingerprint for 42.
Report the effective seed alongside its origin. A checkpoint, a
[controlled comparison](vfs-gap-analysis.md#can-these-results-be-paired)
and [parameter transfer](GAP_ANALYSIS.md#e-what-can-travel-between-runs)
each need their own compatibility check.

### What does launch repeat?

I counted calls to `DeclarationStore.discover` during one
[launch resolution](../../src/townlet/config/resolved_launch.py#L38-L99).
A cold launch made three and left no cache. With a current cache it
made two. The launcher discovers the levels and origins. The compiler
[discovers again before checking the cache](../../src/townlet/universe/compiler.py#L153-L184)
and on a miss [rechecks for edits](../../src/townlet/universe/compiler.py#L282-L302).
The counts concern startup. They do not establish a per-tick cost.
Keep the changed-source check. Reuse a single captured set of inputs
for selecting, diagnosing and compiling a launch.

## What the editor can explain

**Q17, q18, q23 · Partial.** I counted authored scalar values, including
explicit nulls and list elements. Keys, comments and empty containers
do not count. These counts describe the size of each pack. A single choice
may supply many values.

| Editable example | YAML files | Values | Brain, learner, evaluation and run |
| --- | ---: | ---: | ---: |
| [Schoolyard](../../examples/schoolyard/) | 4 | 213 | 49 |
| [Transaction alerts](../../examples/transaction-alerts/) | 3 | 189 | 49 |

Both carry 11 brain, 25 learner, seven evaluation and six run values.
The [20-minute ambition](../../docs/architecture/EXPERIMENTS.md#1-who-an-experiment-is-for)
needs a human trial. Replacing the learner with the q17 example
`{starter: small_dqn_v1}` produced missing learner field errors.
[The public commands](../../src/townlet/universe/__main__.py#L538-L555)
offer no starter materialisation. A schema can help a form without
providing the missing choices.

**What works.** I changed Job’s payment to `monye + 10.0`. The
[authoring queries](../../docs/config-schemas/authoring.md) still
listed `money` as a float for an affordance command. Compilation
refused the unknown name at `world.yaml:25` and identified Job’s
first start command. This is useful feedback while editing a pack.

**What an editor would have to guess.** Setting seed and world count
to −1 on the same line produced two errors with the same code and
location. The messages named different fields. The
[structured response](../../src/townlet/universe/authoring.py#L192-L226)
gave no separate field path. Preserve the
[original field location](../../src/townlet/universe/declarations.py#L133-L167)
in a form an editor can use without parsing English. The family queries
returned scope, required status, catalogue and schema information.
They supplied no field tiers or complete account of effective values.

**A real type disagreement.** I supplied the YAML boolean `true` in
three places independently. The [run declaration](../../src/townlet/config/run_config.py#L16-L30)
accepted it as seed 1 and refused it for world count. Both appear as
integers in the editor schema. The [episode limit](../../src/townlet/config/level_config.py#L52-L64)
accepted it as one tick. The launch override rejected a boolean seed.
Reject the wrong type where it was written and explain the expected
integer. A successful conversion can change the whole run.

**Inspection is useful but incomplete.** Level JSON showed the world
roster, groups, layout, token rows, identities and advisories. It lacked
the full action table, readable phase order and complete field origins.
[An earlier brain trial](GAP_ANALYSIS.md#b-the-brain-changed-before-training)
found that a level replacement can also escape the author’s attention.

## What the compiler could have told me

**Approved · Partial.** Change only the maximum used to normalise
`money` from 100 to 50. Keep its actual bounds at 0 and 100 and
leave clipping enabled. In a directed walk, the money channel read
0.8 at 40, 1 at 50 and 1 at 90. Other channels still changed.

- `validate` and `compile` accepted the pack. Level inspection gave
  no warning about the clipped range. The authoring API returned
  no diagnostics with caching off, on population of the cache or on
  a cache read.
- `check --level L0 --ticks 1 --seed 7` reported saturation even
  though money stayed at zero in the sample. The
  [calculation](../../src/townlet/universe/behavior_check.py#L244-L260)
  needs only the declarations. It belongs in compile feedback and trainer
  pre-run under [decision 12k](bac-review.md#when-should-the-author-see-a-warning).
  An author can deliberately withhold the exact balance.
- The same check reported no saving or collapse in that one tick.
  Those findings depend on the sample. Preserve the seed, level and
  sample size. A longer walk can give a different answer.

**Two equivalent buttons.** I added IDLE and WAIT, both always enabled
with no writes or commands. Compilation succeeded. A seven-tick check
at seed 7 reported them indistinguishable and [returned status 1](../../src/townlet/universe/__main__.py#L528-L536).
That result concerns the sampled successors. A player may be testing
whether the policy favours one of two identical choices.

**An actual invalid result.** Replace the fatigue increment with
`1.0 / money`. The worker starts with no money. The first right move
raised `ExpressionDomainError` naming the fatigue expression and world
index 0. Repeating with `money > 0.0` as the rule condition allowed
the move and left tiredness at zero. The compile check should catch
provable failures and preserve valid guarded uses. For failures that
depend on live values, keep the [runtime trace](design-review.md#a-valid-result-or-a-clear-failure)
with source, state and affected participants.

## One episode with no learning

Use one worker for one episode, a checkpoint interval of one, replay
minimum 500 and an update every four ticks. Set the saving condition to
`money >= 0.0`. The worker starts at zero and money is bounded below
by zero. The first transition will end the episode.

| Declared time limit | What happened |
| ---: | --- |
| 499 | [Compile refused](../../src/townlet/universe/validation/semantics.py#L485-L567) with `FLAT_REPLAY_UNTRAINABLE`. Only 496 transitions can be available by the last possible update. |
| 500 | Compile succeeded. A one-tick check reported a completed episode with a saving rate of 1. The CPU trainer stopped after one actual tick with zero optimiser updates. |

The [trainer caught it](../../src/townlet/demo/runner.py#L928-L948).
The earlier calculation correctly bounded the schedule, yet missed a
tighter bound from the ending predicate. A reported success rate of one
cannot establish that anyone learned. Apply the update requirement to
the declared training objective. [An authored policy](bac-review.md#a-non-ml-policy-is-a-complete-brain)
or explicitly frozen component may be doing exactly what was requested.

## What remains to build

- **Original and fork.** The [current cache writer](../../src/townlet/universe/compiler.py#L703-L730)
  removes superseded local files. Preserve a shared experiment separately.
  A recipient needs a way to inspect the original and save a changed
  copy with its origin. Display support alone does not provide that.
- **New teaching material.** The [curriculum factory](../../src/townlet/curriculum/factory.py)
  constructs a static curriculum. I found no declaration or trainer path
  to admit a new lesson under a compiled teaching input, record its
  intervention and restore it. [The design](compiler-review.md#a-new-lesson-during-training)
  requires all three.
- **Work per step.** The compiler [builds a schedule](../../src/townlet/vfs/transition_schedule.py#L237-L283)
  and [rebuilds it on load](../../src/townlet/universe/compiled.py#L824-L850).
  The [VFS trials](vfs-gap-analysis.md#which-stock-did-the-rule-read)
  still found a stale named value and [255 additions](vfs-gap-analysis.md#what-one-rule-costs)
  for eight doublings. Preserve the timing of each read before optimising.

### What optimisation used to mean

There was real work behind some early “compiled” claims. The environment
consumed prepared depletion and cascade inputs and used an hourly
availability table
(`1dad787b640:src/townlet/environment/vectorized_env.py:486–496,795–808`).
Other names overstated the product. Just before the old optimisation
module disappeared, its position map stored `None` for every target
(`6530a73502d^:src/townlet/universe/compilers/optimization.py:114–118`).

Five tensor functions once used TorchScript
(`c6c6b52473b^:src/townlet/vfs/vtc_kernels.py:8–80`).
`c6c6b52473b` removed the decorators and kept the calculations.
A later design still described scripted kernels
(`a800da6a:docs/architecture/VFS.md:1138–1145`). Today this
[module](../../src/townlet/vfs/vtc_kernels.py#L1-L10) contains an
eager masked write. This history establishes a change of execution
method. It supplies no timing result. Test whether a [general plan](compiler-directed-batching.md#a-plan-for-one-compiled-level)
removes repeated work for several experiments before choosing a backend.

## Scope of the checks

These were temporary CPU variants of the two recovery examples at
the stated merge, using the same installation for reload. The 375
targeted tests passed across declaration handling, authoring queries,
diagnostics, compiled products, serialisation, cache publication and
launch overrides. The new examples above were separate experiments.
No full repository gate, cross-platform trial or external game handoff
was run for this documentation review.
