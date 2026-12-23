# Hamlet 0.3.0 gap analysis

**23 December 2026 · checked at `cee9fcf7`**, the 0.3.0 candidate. The `v0.3.0` tag
has the same contents. Line numbers refer to that commit.

This page compares every page in [docs/architecture](../docs/architecture/) with the code, in
both directions. The [ordered list of specs](#specs-to-implement) at the end turns the gaps
and the next milestone into OpenSpec changes.

## What it comes to

**Most of what the architecture pages call built is built.** The detailed notes, kept outside the
repository, list more than 300 checked claims that hold. The format numbers, the schema hashes, the declaration
families and all 1,543 relative links agree with the code. All 31 main specs validate, and
every pack under `configs/` compiles.

**Nothing found here needed to stop the 0.3.0 release.** No gap loses data, corrupts a save or
changes the result of a pack that ships in the repository. Three limits are worth one line each
in the release notes. Training needs Linux ([G22](#g22)). A run that used flat `prioritized`
replay cannot be a transfer donor ([G5](#g5)). A numeric slot counts as free only below zero
([G19](#g19)).

**The largest missing piece is planned work.** Each world holds one agent, and the pages say so.
[Two workers in one world](../docs/roadmap.md#two-workers-in-one-world) needs changes in
[about 40 places](#what-assumes-one-agent-per-world), and several would give wrong answers in
silence if only the capacity check were lifted.

| Kind | Meaning | Count |
| --- | --- | --- |
| [Defect](#defects) | The code does something wrong, or breaks a rule that the pages say is met | 11 |
| [Partly built](#partly-built) | A claim marked built is true only in part | 7 |
| [Not documented](#not-documented) | Built behaviour that an author or operator needs and cannot find | 9 |
| [Stale page](#stale-pages) | The code is right and the page is wrong or behind | 24 |
| [Choice](#choices) | The page and the code differ, and nothing written settled which should move. Six are now decided | 9 |
| [Planned](#planned-work) | The page openly marks it as next, target or pending. Not a failure of 0.3.0 | 8 areas |

No gap is rated high. A medium gap can mislead an author, stop a run or block a feature. A low
gap is a nuisance, or needs an unusual pack.

## How it was checked

Every page was read in full. A claim counted as true only when the source or a test showed it,
and a "Built" label was treated as a claim to test. Each possible gap was then searched for
evidence against it. The main ones were run.

| Label | What it means |
| --- | --- |
| Run | Reproduced on Python 3.14 and PyTorch 2.15 on a CPU, with a pack or a small script |
| Forced | Reproduced by simulating the condition, such as a missing operating system function |
| Read | Established from the source and tests, and not executed |

The test suite is not evidence here. It passes at this commit with every gap below present, so it
says nothing about them. Each code change adds the tests that would have caught its gap.

## Defects

<a id="g1"></a><a id="g2"></a><a id="g3"></a><a id="g4"></a><a id="g5"></a><a id="g6"></a><a id="g7"></a><a id="g8"></a><a id="g9"></a><a id="g10"></a><a id="g11"></a>

| Gap | What the page says | What the code does | Checked | Severity | Closed by |
| --- | --- | --- | --- | --- | --- |
| **G1** A clock that does nothing | [q25](../docs/architecture/DECISIONS.md#q25): what parses but never runs is refused | `active_temporal: true` and `day_length: 24` compile on a stratum with `temporal_support: disabled`. There is no clock, and `inspect` reports "24 ticks per day". `environment/vectorized_env.py:425`, `universe/inspection.py:360` | Run | Low | [1](#c1) |
| **G2** The `sample` command accepts anything | [UAC §4.3](../docs/architecture/UAC.md#43-expressions) and [COMPILER §4](../docs/architecture/COMPILER.md): an invalid value raises a located error | Extra parameters are ignored, so `normal` with `min` and `max` is not truncated. Reversed bounds, a negative `std` and `p: 3` are accepted. A rate of 0 or −1 becomes 1e-8 and drew 126,322,224. `lognormal` stored infinity. The same draws written as expressions are refused. `config/effects_config.py:273`, `effects/executor.py:545-592` | Run | Medium. No shipped pack uses `sample` | [1](#c1) |
| **G3** An ignored `clamp` | [VFS §12](../docs/architecture/VFS.md#12-known-gaps-and-open-questions): refusal of inert fields is settled | `claim_if_free` accepts a `clamp`, ignores it and still changes the experiment's identity. A claim of 7 with `clamp: [0, 5]` stores 7. `vfs/vtc.py:1169` | Run | Low | [1](#c1) |
| **G4** A refusal that loses its place | [COMPILER §6](../docs/architecture/COMPILER.md#6-diagnostics): refusals carry a stable code, file and line | `fraction(0.5)` inside an authored function ends in `UNCLASSIFIED_REFUSAL ... is not a valid ErrorCode`, located at line 1 of the pack folder. The code is raised but never registered. `world/expression/functions.py:397`, `universe/compilers/expressions.py:165` | Run | Medium | [1](#c1) |
| **G5** One replay type cannot donate | [RUNTIME §8.4](../docs/architecture/RUNTIME.md): transfer moves compatible parameters and ignores the donor's replay | A donor trained with flat `prioritized` replay is refused by the restricted decoder, because that replay saves NumPy arrays the decoder does not admit. Uniform and `sequential_prioritized` work. `training/prioritized_replay_buffer.py:863`, `training/transfer.py:398` | Run | Medium. It fails safely | [3](#c3) |
| **G6** Readers left off the list | [CAC §5](../docs/architecture/CAC.md#5-the-compiler-checks-every-stage): "Inspection lists every reader of a setting" | A reward weight that reads a practice setting is missing from the list. Curiosity weights and movement functions are left out by the same code. `universe/inspection.py:187` | Run for rewards, read for the rest | Medium | [6](#c6) |
| **G7** A successful compile that reports failure | [COMPILER §8.2](../docs/architecture/COMPILER.md#82-cache) | If another process removes the old cached file first, `compile` exits with `CACHE_WRITE_FAILED` although the new file is in place. `universe/compiler.py:715-742` | Forced | Low | [5](#c5) |
| **G8** One bad save stops the viewer | [VISUALISATION §1](../docs/architecture/VISUALISATION.md#1-know-which-run-you-are-watching), and a comment in the code that the server "keeps serving its previous valid checkpoint" | With automatic loading on, a save that cannot be served stops play, and each resume tries it again. A manual refresh ends the open episode before it checks that the save fits the experiment. `demo/live_inference.py:577-588, 1063` | Read | Low. Training is unaffected | [5](#c5) |
| **G9** Two colours for one meter | [Presentation reference](../docs/config-schemas/presentation.md): one colour rule | The mapless dashboard uses its own rule. At 0.2 of the range the panel is red and the dashboard amber. `frontend/src/components/AspatialView.vue:78` | Read | Low | [5](#c5) |
| **G10** A required name that names nothing | [Vision](../docs/vision.md#what-it-refuses-to-be): accepted options that nothing consumes are deleted | `experiment_name` is required "for runtime batch labeling and telemetry". It is stored once and never read. `environment/vectorized_env.py:463-471` | Read | Low | [1](#c1) |
| **G11** The second save fails on macOS | Only `pyproject.toml` says Linux | Publishing a second save calls `os.listxattr`, which macOS lacks. With that function removed, a run stops after its first save. `training/checkpoint_utils.py:1489` | Forced | Medium on macOS, none on Linux | [4](#c4) |

## Partly built

<a id="g12"></a><a id="g13"></a><a id="g14"></a><a id="g15"></a><a id="g16"></a><a id="g17"></a><a id="g18"></a>

| Gap | What is true | What is missing | Checked | Severity | Closed by |
| --- | --- | --- | --- | --- | --- |
| **G12** Write permission on objects | [VFS §4.3](../docs/architecture/VFS.md#43-engine-dynamics-and-the-write-check): actions, rules, interactions and an item's own programs are checked at compile | A write to an item member through a `for_each` loop or an item effect is checked only when it runs. The pack compiles, then the run stops with `PermissionError`. `universe/validation/static_access.py:159` | Run | Medium | [2](#c2) |
| **G13** Failure reports | Four error types name the run, the batch and the last safe save. [RUNTIME §6](../docs/architecture/RUNTIME.md) says diagnostics identify the save | Other failures lack them. An exhausted work limit names its world, tick and chain, and not the run, batch or save. The main specs require the save only for calculation errors. `demo/runner.py:1627` | Run for the error type, read for the note | Medium | [3](#c3) |
| **G14** Comparisons | [CAC §6](../docs/architecture/CAC.md): stage and settings must match | The page says a comparison also matches the candidate. `compare_runs.py` always plays the latest learner and has no option for a candidate or a baseline. `scripts/compare_runs.py:29, 247, 337` | Run | Medium | [8](#c8) |
| **G15** Transitions that can never fire | A stage that no transition reaches is refused | A condition that needs 10 samples from a window of 5 compiles in silence, and the lesson never changes. [CAC §5](../docs/architecture/CAC.md#5-the-compiler-checks-every-stage) names unreachable triggers only inside a wider proposal, and not in its list of what is missing. `config/practice_config.py` | Run | Medium | [6](#c6) |
| **G16** Replay eligibility | [Decision 1](../docs/architecture/DECISIONS.md#changing-lessons) is listed as built: a rule "over permitted evidence" | The rule reads two numbers, the collected stage and the active stage. Payments, endings and age are stored but not readable. `vfs/namespace.py:430` | Read | Low | [Page](#stale-pages) |
| **G17** Shared random sequences | [UAC §6.5](../docs/architecture/UAC.md) says item placement and timing share a stream | The `world-randomness` spec wants inspection to identify a shared sequence. It does not mention this one. `items/manager.py:278` | Read | Low | [5](#c5) |
| **G18** An entropy label | The viewer shows no misleading entropy | [VISUALISATION §2](../docs/architecture/VISUALISATION.md) wants it labelled as a score statistic wherever it appears. TensorBoard calls it `Policy_Entropy`. `demo/runner.py:1812` | Read | Low | [5](#c5) |

## Not documented

<a id="g19"></a><a id="g20"></a><a id="g21"></a><a id="g22"></a><a id="g23"></a><a id="g24"></a><a id="g25"></a><a id="g26"></a><a id="g27"></a>

| Gap | What happens | Why it matters | Checked | Severity | Closed by |
| --- | --- | --- | --- | --- | --- |
| **G19** When a numeric slot is free | A slot counts as empty only below zero. Slots that start at 0 compile without a warning and can never be claimed. The same pack starting at −1 works. `vfs/vtc.py:1280-1308` | The natural pack does nothing. [VFS §6.4](../docs/architecture/VFS.md#64-occupancy-claims) never defines "free" for a number | Run | Medium | [1](#c1) |
| **G20** Effects tick newest first | Two effects on one target run in reverse order of creation. Adding 10 and then applying (x + 1) × 2 gave 12, where creation order gives 22. Across targets, the one that first had an effect in the episode goes first, even with a newer effect. `effects/manager.py:805, 813` | Results depend on an order that no page states. Interrupts, delayed work and collections use creation order | Run | Medium | [7](#c7) |
| **G21** The distributions of `sample` | No page lists them, their parameters or their targets | An author has to read Python | Read | Low | [1](#c1) |
| **G22** Training needs Linux | With `fcntl` missing, as on Windows, `run_demo.py` stops at import. `validate` still works, so the problem appears late. `demo/training_feed.py:17` | README, CONTRIBUTING and SECURITY do not say it. **Decided** on 24 December 2026: refuse Windows clearly now, and port later | Forced | Medium | [4](#c4) |
| **G23** Loading a save can run code | Resume, the viewer, evaluation and comparison load with `weights_only=False`. `training/checkpoint_utils.py:1397, 1674` | [SECURITY.md](../SECURITY.md) says so plainly. The pages where people load a save do not: RUNTIME §8.4, `run.md`, `evaluation.md`, `candidate.md` and EXPORT | Read | Medium | [3](#c3) |
| **G24** "The same execution profile" | [RUNTIME §8.1](../docs/architecture/RUNTIME.md#81-what-is-promised) promises exact resume on it. Only the device name is checked. A save neither records nor compares thread count, PyTorch version or GPU model. The compiled artifact records the PyTorch version for its cache. `exploration/curiosity_checkpoint.py:79` | The manual says that thread count can change trained weights, and sharing a recipe relies on the phrase | Read | Medium | [4](#c4) |
| **G25** Recording can stop training | A failed recording write, or a full queue, raises into the training loop. `recording/recorder.py:107, 242` | `max_queue_size` has no explanation. The queue did not fill in trials at sizes 8, 200 and 1,000, so a full queue is probably rare | Read. Not reproduced | Low | [3](#c3) |
| **G26** Saves are never removed | Every periodic save is kept, and each new one re-reads the previous one in full. `training/checkpoint_utils.py:1538` | Long runs use disk that nobody budgeted | Read | Low | [Page](#stale-pages) |
| **G27** Curiosity across lessons | Adaptive curiosity can anneal to its floor on an easy lesson, and nothing raises it for the next one. `exploration/adaptive_intrinsic.py:67` | A plan must say what happens to priorities and reward scale, and is not told that curiosity carries over | Read | Low | [6](#c6) |

## Choices

K1 to K6 were decided on 23 December 2026, each as recommended. The spec named beside each one
follows that decision, and records it in DECISIONS when it is built. K7 to K9 are open.

Some designs also list smaller questions under "Open assumptions". Those are not decided.

<a id="k1"></a><a id="k2"></a><a id="k3"></a><a id="k4"></a><a id="k5"></a><a id="k6"></a><a id="k7"></a><a id="k8"></a><a id="k9"></a>

| Choice | What is written | What happens today | Decision, or recommendation where open | Spec |
| --- | --- | --- | --- | --- |
| **K1** Can a lesson change what a reward is worth? | [q55](../docs/architecture/DECISIONS.md#q55) allows it only as a ramp with rescoring. [CAC §3](../docs/architecture/CAC.md) also says a fixed definition may read a changing value | A reward weight can read a practice setting. It changes at once, and old payments stay in replay. Run | **Decided.** Allow it, and warn the author with the consequence. This is looser than q55 | [6](#c6) |
| **K2** Should a curiosity change block transfer? | [q59](../docs/architecture/DECISIONS.md#q59) moved curiosity to the learner because it blocked transfer. [BAC §2.10](../docs/architecture/BAC.md#210-transfer) says it is still checked | Changing the predictor's learning rate alone gives `reward_mismatch` on every action. Run | **Decided.** Allow the transfer and report the difference | [9](#c9) |
| **K3** Should loading a save be able to run code by default? | SECURITY.md says it must, because saves hold Python objects. A [proposal](../docs/architecture/DECISIONS.md#proposals-not-decided) would hide unsafe loading behind a hard-to-reach setting | Transfer already decodes the same whole file safely. Only flat `prioritized` saves failed there | **Decided.** Use the safe decoder everywhere, with no unsafe mode for now. The proposal stands as later work | [3](#c3) |
| **K4** Which order should effects tick in? | Nothing | Newest first ([G20](#g20)) | **Decided.** Creation order, oldest first. The spec applies it across the targets of a scope in each world | [7](#c7) |
| **K5** How far does the unused layer rule reach? | [Decision 6](../docs/architecture/DECISIONS.md#later-learning-choices) covers a `q` head with no hidden layers. COMPILER §12.2 says to keep the dueling contract separate | An encoder with `hidden: []` has the same fault. Changing its unused activation changed the brain hash. Run | **Decided.** Apply the rule to the encoder as well as the `q` head. The spec assumes that dueling heads stay as they are | [10](#c10) |
| **K6** Is wall disclosure a level setting? | [q29](../docs/architecture/DECISIONS.md#q29): exposure is set per experiment. [q30](../docs/architecture/DECISIONS.md#q30): one token per blocked region | `structure_disclosure` is set per level, and its `local` mode publishes fragments instead of regions | **Decided.** Keep it per level, like vision under q62, and correct the page. Record both modes under q30 | [11](#c11) |
| **K7** Can a flat brain be exported for play? | [EXPORT](../docs/architecture/EXPORT.md#which-combinations-can-travel) limits further training to token-set encoders, and leaves flat export undecided | No export exists. The default curriculum and all seven reference packs use flat encoders | Open. Yes for play, no for further training | None yet |
| **K8** What colour is a meter with no declared colour? | [VISUALISATION §3](../docs/architecture/VISUALISATION.md): a name supplies no meaning | High reads as green and low as red. `fatigue` in the transaction example shows green at its worst | Open. One neutral colour | None yet |
| **K9** Keep or delete surface that nothing uses? | The vision calls it debt | `Role.GATES_TRANSFER`, four unreferenced helpers, about 20 called only by tests, and a pack named `L5_multi_agent` that holds one agent per world | Open. Delete the first group. Rename the pack when the second worker lands | None needed |

## Stale pages

One documentation change, [spec 11](#c11), closes all of these. None needs code.

| Page | What to correct |
| --- | --- |
| PRIMITIVES §3 | "What ships today" has no row for `functions` or `movement` |
| PRIMITIVES §2 | It calls typed inputs to a library "a current gap". Authored functions take them. The item half of that sentence is still true |
| COMPILER §§1, 5, 9 | Practice plans, candidates and movement are never mentioned, although all are compiled and `practice` and `movement` gate resume |
| COMPILER §2, §12.1 | Replay checks report as stage 5, not stage 3. `universe/compilers/expressions.py:512` |
| COMPILER §4 | Claim proofs, branch conflicts and same-tick cycles are worded as requests. They are built, tested and already in main specs |
| COMPILER | 32 line citations point at an old commit. One names code that no longer exists |
| VFS §6.1 | "Four typed programs". There are five, with movement. `vfs/transition_schedule.py:39` |
| VFS §4.3, §6.2 | Movement functions and practice settings also write state |
| VFS §2, §7 | The list of expression users stops before practice, replay, candidates, measures and movement. The table marks replay eligibility as a target |
| VFS §5.1, §9.2 | "No identity key includes a slot index" is untrue of local wall fragments |
| VFS §5.1 | A sentence beginning "This can preserve distinctions" lost the sentences it referred to. Reports R1 to R9 are named, and no output prints those labels |
| VFS §8 | `observation_schema_hash` does not cover the token payload schema. `universe/token_hashes.py:100` |
| `variables.md` | Line 398 says integers cannot be observed. Line 380 and the code say that they can |
| UAC §§1.2, 4, 8 | Movement functions are missing from the rules surface and from what an author can do about position |
| UAC §4.3, §4.5 | Three line citations are wrong |
| STRATA status, §§2, 5 | `resolve_move` handles edges and walls now, not `apply_movement` |
| STRATA | "At `07b865072` or `00f971ec`". Eight citations are wrong at the second |
| RUNTIME §10 | The viewer can follow any world, not only its first |
| RUNTIME §4, §9 | `TerminalProgram` is `CompiledTerminals`. The process map omits practice, candidates, the feed and delayed work. Replay and curiosity readings are not on the device |
| VISUALISATION §3 | It asks for faster replay totals. They are built. `environment/reward_ledger.py:54` |
| VISUALISATION §§1, 3 | Failed loads do reach the client. `list_recordings` affects one connection |
| REFERENCE_EXPERIMENTS | "What can I run?" omits side view, collections and the model pack |
| DECISIONS | q55's evidence is stored already. q30 has no record of local fragments. The proposed items-and-effects reference exists as Lunchbox and Workshop. "Permitted evidence" is two stage numbers ([G16](#g16)) |
| `presentation.md` | It names a method that is gone |

The same change adds the short notes that [G26](#g26) needs.

## Planned work

The pages mark all of this as unbuilt, and the code refuses it instead of ignoring it, apart
from the cases listed as gaps above.

| Area | Planned | What is refused today | State of the design |
| --- | --- | --- | --- |
| **Two workers, A45** | Capacity and active count, an agent axis, presence and departure, separate world endings, reward per agent, a shared network, location by instance, reductions over a group | Agent capacity above 1. `config/groups_config.py:131` | Decided in q1, q3, q7, q27, q31, q42 and q54. Field names are open |
| **Two workers, A46** | Contested requests, cell capacity and blocking, sight of other agents, more kinds of reader, a self reference | Any role except engine and agent | Decided in q8, q33, q38, q39 and q66. The primitive for contests is open |
| **World rules** | Computed effect strength and item quantity, exact item integers, computed item members, authored arrivals, creating an object inside a collection, target choice, observation gates, cancelling one delayed job, folds over collections | Each by type or as an unknown field | The first two are ready |
| **Space** | A discrete line, direct control, rules along a path, networks, readable zones, continuous walls and mixed axes | Each by schema | The line is ready. The last two are deferred by decision |
| **Authoring** | Pack constants and level overrides, templates and starters, settings tiers, launch without the source, forks, the web editor | Unknown wrappers, and a file given to the launcher | Launch from a file is close to ready. The rest need syntax |
| **Brains** | Several brains, vetoes, rule-only brains, teaching, foresight, signals, memory across episodes | Unknown fields, and one brain per level | Outcomes decided, syntax mostly open |
| **Training and evidence** | Curriculum plans, reward ramps, saves inside an episode, continuing worlds, trial sets, validation worlds, donor exposure, evolution | Mostly no syntax | Reward ramps and donor exposure are closest |
| **Viewer and export** | Demonstrations, standalone replay, 3D, frozen-brain questions, sensors, model export | No command exists | Export waits on [K7](#choices) and a file format |

### What assumes one agent per world

The refusal of capacity 2 is safe. With that check and the token check removed in a scratch copy,
a third check still stopped the compile. These sites raise nothing by themselves, so they need
tests before anyone lifts the guards.

| Site | What would go wrong in silence |
| --- | --- |
| `vfs/registry.py:193` | The number of worlds is taken from the number of agents. This is the root of the change |
| `effects/context.py:226, 386` | An agent's row is used as its world, so agent 1 would write world 1's global state |
| `effects/collections.py:11` | `for_each: all_agents` visits one agent |
| `world/expression/functions.py:1754` | A reduction selects the single candidate |
| `environment/action_executor.py:311` | Requests resolve in row order, which [q38](../docs/architecture/DECISIONS.md#q38) forbids |
| `vfs/vtc.py:1199` | A claim assumes that nobody competes for it |
| `environment/token_publishers.py:297` | Other agents' positions have no world axis, so every world would see the same ones |
| `exploration/action_selection.py:17` | Two workers in a world would draw the same exploration noise |
| `training/opportunity.py:88`, `universe/storage.py:59` | Training steps and memory would be undercounted |

The detailed notes hold the full list, grouped by state, expressions, rules, effects, items,
interaction, placement, observation, draws, endings, learning, saves and output.

## Specs to implement

Each item is an OpenSpec change in [`changes/`](changes/) with a proposal, design, requirements and
tasks. A built item names the specs that now hold its rules. Do them in this order unless a dependency says otherwise.

**First, make 0.3.0 mean what it says.** These are small, mostly independent, and close every
defect. Doing them first gives the milestone a base whose refusals and reports can be trusted.

| # | Change | Closes | Depends on | Why here |
| --- | --- | --- | --- | --- |
| <a id="c1"></a>1 | `refuse-settings-without-effect` | G1, G2, G3, G4, G10, G19, G21 | None | **Built.** The rules are in [command-sampling](specs/command-sampling/spec.md), [slot-claims](specs/slot-claims/spec.md) and [author-diagnostics](specs/author-diagnostics/spec.md) |
| <a id="c2"></a>2 | `check-object-writes-at-compile` | G12 | None | **Built.** The rule is in [object-references](specs/object-references/spec.md) |
| <a id="c3"></a>3 | `load-saves-as-data` | G5, G13, G23, G25, K3 | None | **Built.** The rules are in [checkpoint-loading](specs/checkpoint-loading/spec.md), [policy-transfer](specs/policy-transfer/spec.md) and [run-failures](specs/run-failures/spec.md) |
| <a id="c4"></a>4 | [record-the-execution-profile](changes/record-the-execution-profile/proposal.md) | G11, G22, G24 | 3, for the save format | Exact resume is a central promise and rests on an undefined phrase |
| <a id="c5"></a>5 | `keep-the-last-good-result` | G7, G8, G9, G17, G18 | None | **Built.** The rules are in [compiled-experiment](specs/compiled-experiment/spec.md), [training-observation](specs/training-observation/spec.md) and [world-randomness](specs/world-randomness/spec.md) |
| <a id="c6"></a>6 | `explain-lesson-consequences` | G6, G15, G27, K1 | None | **Built.** The rules are in [practice-progression](specs/practice-progression/spec.md) |
| <a id="c7"></a>7 | `tick-effects-in-creation-order` | G20, K4 | None | **Built.** The order is in [command-delivery-order](specs/command-delivery-order/spec.md) |
| <a id="c8"></a>8 | `compare-any-saved-policy` | G14 | None | **Built.** The rules are in [paired-evaluation](specs/paired-evaluation/spec.md) |
| <a id="c9"></a>9 | [transfer-across-curiosity-changes](changes/transfer-across-curiosity-changes/proposal.md) | K2 | None | One rule in one place |
| <a id="c10"></a>10 | [refuse-unused-layer-settings](changes/refuse-unused-layer-settings/proposal.md) | K5 | None | Already approved. It breaks brain identities, so batch it with 7 |
| <a id="c11"></a>11 | [correct-architecture-pages](changes/correct-architecture-pages/proposal.md) | All stale pages, G16, G26, K6 | None. Can run at any time | No code. Doing it early stops finished work being planned again |

**Then the milestone, two workers in one world.** Changes 12 to 14 complete the roadmap's two
steps. Changes 15 and 16 finish A46.

| # | Change | Delivers | Depends on | Why here |
| --- | --- | --- | --- | --- |
| <a id="c12"></a>12 | [add-agents-to-a-world](changes/add-agents-to-a-world/proposal.md) | A45: capacity, active count, own state, location, choices and reward, one shared network | 1, 7 | Every later item needs an agent axis |
| <a id="c13"></a>13 | [end-agents-and-worlds-separately](changes/end-agents-and-worlds-separately/proposal.md) | A45: departure, world endings, an empty world | 12 | A second worker is not useful if one ending stops both |
| <a id="c14"></a>14 | [settle-contested-requests](changes/settle-contested-requests/proposal.md) | A46: two requests for one unit, slot or object | 12, 13 | The roadmap's second step |
| <a id="c15"></a>15 | [share-space-between-agents](changes/share-space-between-agents/proposal.md) | A46: cell capacity, blocking, spawn separation, agents without a place | 12, 14 | Entering a cell is a contest, so it reuses 14 |
| <a id="c16"></a>16 | [see-other-agents](changes/see-other-agents/proposal.md) | A45: reductions over a named group. A46: declared sight of others, self reference | 12, 13 | It changes the token layout, and is only useful once others can come and go |

**Independent work that is ready.** Any of these can fill a gap between the larger pieces.

| # | Change | Delivers | Depends on |
| --- | --- | --- | --- |
| <a id="c17"></a>17 | [compute-command-amounts](changes/compute-command-amounts/proposal.md) | Effect strength and item quantity from an expression | 1 |
| <a id="c18"></a>18 | [keep-exact-item-integers](changes/keep-exact-item-integers/proposal.md) | Whole-number members on objects | None |
| <a id="c19"></a>19 | [add-discrete-line](changes/add-discrete-line/proposal.md) | A one-dimensional grid | None |
| <a id="c20"></a>20 | [launch-a-compiled-experiment](changes/launch-a-compiled-experiment/proposal.md) | Run a compiled file without its source pack | 4 |

**Not written yet, and why.** Pack constants and templates need their syntax settled. Export needs
[K7](#choices) and a file format. Several brains wait for the milestone. Teaching quality is an
open investigation in [#213](https://github.com/tachyon-beep/hamlet/issues/213), and a spec cannot
settle it.

## What was not checked

- **CUDA.** There was no GPU, so nothing here was run on one.
- **macOS and Windows.** G11 and G22 come from removing the missing functions on Linux.
- **G8 end to end.** An attempt to reproduce it in the viewer did not finish. It rests on reading.
- **The browser tests.** Only the Python side was installed.
- **GitHub issues.** Overlap was checked against the roadmap, the vision and the specs.
- **Measured figures.** Timings and learning results quoted in the pages were compared with their
  linked records and not measured again.
