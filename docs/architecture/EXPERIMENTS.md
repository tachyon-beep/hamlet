# Experiments: what you measure, what you call done, and how you compare

Document date: 2026-12-11, updated 2026-12-13 for main 00f971ec.
Status: Decided design. Rulings are John's, 11-13 Dec 2026, numbered as in
[OPEN_QUESTIONS](OPEN_QUESTIONS.md) (decisions log: [CHANGES](CHANGES.md)).
New document. §2 and parts of §3 describe what is built; the rest is **target design** and is
marked as such.

File:line evidence cites main 07b865072 (11 Dec) unless it names 00f971ec. *Landed since*
notes mark what PRs #121-#125 changed on 12-13 Dec; where a note and older text disagree,
the note is current.

The five pillars say what a world is (Strata, UAC on VFS), what a mind is (BAC) and how both
become one artifact (the compiler). This document is the layer above them: the experiment. In
John's words, Hamlet is "a system that lets you build any DRL experiment you can think of out of
primitives and compare it against another one of a similar design", and on a 0-D stratum with one
meter called `zyjkl` an experiment is just "what are you measuring and what are you calling done".

The reference experiments found that the three gaps touching every experiment are all in this
layer, not in world physics: no declared measure, no way to compare two experiments, and no
starter tier for the training setup (REFERENCE_EXPERIMENTS.md, "What the three say about the
gaps").

---

## Status

| Capability | Status | Evidence |
| --- | --- | --- |
| "Done" as authored success and failure terminals | Built | `docs/config-schemas/terminals.md`; UAC.md §4.7 |
| Step cap, budget and shutdown as explicit cut reasons, not terminals | Built | RUNTIME.md §6; `max_steps_per_episode` bootstraps from the stored successor |
| Reward as declared drive terms (extrinsic, shaping, potential, intrinsic) | Built | `universe/compilers/rewards.py`; `docs/config-schemas/drive.md` |
| Evaluation of one checkpoint under a declared protocol, per drive term | Built, but not held out: it scores the checkpoint's training roster | `demo/policy_evaluation.py:1-16`; `scripts/evaluate_policy.py`; 00f971ec: `demo/policy_evaluation.py:108-115` |
| A held-out world set per experiment (q56) | Ruled, not built | no world set in `config/evaluation_config.py` at 00f971ec; RUNTIME.md §10 |
| Learning check (#8): trained policy against random and wait-only | Built (#125) | 00f971ec: `scripts/learning_check/`, README.md:43-56; scored on the training roster and extrinsic return, so not held out (q56) and not a declared measure (q19) |
| Evaluation reports which terminal fired | Not built: reports survival steps and done/max_steps | `demo/policy_evaluation.py:89-90, 161-165` |
| Curriculum clock and curiosity annealing read a declared measure (q19) | Ruled, not built: they read survival time | `curriculum/completion.py:172-177`; `curriculum/static.py:20`; `exploration/adaptive_intrinsic.py:211-244` |
| Declared measures (read outside the simulation; user tier, q16) | Target, not built | none in `src/` |
| Comparing two experiments of similar design | Target, not built | `policy_evaluation.py` "makes no learning-quality claim; that needs a declared cohort" (`:15-16`) |
| Settings tiers (define / operator config / user settings) | Target, not built: every setting is a pack declaration | COMPILER.md §11.2 |
| Starter tier for brain, learner, evaluation and run | Target, not built | REFERENCE_EXPERIMENTS.md §1 ("The honest count") |
| Changing the experiment during a run (CAC, a sixth pillar, q45) | Target, not built | none in `src/`; `StaticCurriculum` never leaves stage 0 (RUNTIME.md §7); CAC.md |
| Evolutionary primitives (selection, mutation, elitism; set ruled in q21, built after per-brain learners) | Target, not built | `population/base.py:4-5` promises them; nothing implements them |

---

## 1. Who an experiment is for

John named three users on 11 Dec 2026. Each needs something different from this layer.

| User | What they want | What it asks of this layer |
| --- | --- | --- |
| **Students and game designers** (year 10 to designer) | "Look, just declare an agent, health, money, tiredness and then give them a job and a bed", and "get into AI before they realise it's just maths". The end state is a web front end that writes the configs. | Short packs through templates and starters (§5, PRIMITIVES.md); every diagnostic located and in plain words, so a front end can show it. |
| **Professional game developers** | Build "the lightest possible version of Stellaris" in Hamlet, pre-train, then plug the model into the real game for further training. Hamlet provides a guide, not an integration layer. | A stable observation/action contract and a way to take the model out (EXPORT.md). |
| **Pro/am researchers** | Try a throwaway idea without setting up an environment. "Zero setup means take 20 minutes to write out a config and then send it." | Measures, side-by-side comparison and reproducibility (§3, §4). |

The **20-minute target** is the concrete authoring budget. Today the high-school pack takes 16
files, about 159 lines and about 200 values, of which about 38 describe the world
(REFERENCE_EXPERIMENTS.md §1, counted in the grammar of 07b865072; the 12 Dec grammar drops the
`bars` file but adds authored rules and terminals, and has not been recounted). That gap is the main measurable target for templates (PRIMITIVES.md
§4) and the starter tier (§5.3).

The web front end is a **downstream consumer**, not something these documents design. What it
needs from the pillars:

- a machine-readable schema for every family (which fields, which are required, which tier);
- `compile` and `check` diagnostics with stable codes and source locations (COMPILER.md §6-7);
- templates it can list and expand, with the expansion visible (PRIMITIVES.md §4).

> **Open question for John:** should the schema the front end reads be generated from the
> family DTOs (`universe/families.py`), so it cannot drift from what the compiler accepts?

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q23):** The front end's schema is generated from the family DTOs.

---

## 2. Done (built, with leaks)

An episode ends only on a declared terminal (UAC.md §4.7). The pack says which terminals mean
success and which mean failure; the engine has no notion of survival, death or winning. Reaching
the step cap is a **cut**, not a terminal: the capped transition bootstraps from its stored
successor (RUNTIME.md §6).

Survival still leaks in where the runtime judges how well an agent is doing:

- **the curriculum completion clock** reads survival time (`curriculum/completion.py:172-177`,
  `curriculum/static.py:20`), so a pack whose success terminal ends episodes early reads as
  failing. Latent today because the curriculum is static;
- **adaptive RND curiosity annealing** reads survival time (`exploration/adaptive_intrinsic.py:211-244`).
  Live today for any pack using `adaptive_rnd`;
- **evaluation reports** give survival steps and done/max_steps, never which terminal fired
  (`demo/policy_evaluation.py:89-90, 161-165`). The authored outcome is carried on every lane
  outcome, stored in the metrics database and plotted in TensorBoard, but no learning schedule
  or evaluation report reads it (RUNTIME.md §7).

> **Proposal (accepted for the clock and annealing in q19, below):** every reader that judges progress reads a **declared measure**
> (§3), and the default report for an episode is "which terminal fired, after how many ticks".
> Survival time becomes one measure a survival pack may declare, not the engine's yardstick.

> **John's ruling (12 Dec 2026, CHANGES.md q19):** the completion clock and curiosity annealing
> read a declared measure, not survival time. Each evaluation record names the terminal that
> fired (the evaluator fix ruled 11 Dec to land before step B, q53). *Not built yet: at 00f971ec
> both readers still read survival time, and an evaluation record carries only `survival_steps`
> and `end_reason` `done`/`max_steps` (`demo/policy_evaluation.py:90-91`).*

With several agents per world (AGENTS.md §5, step B, which John ruled on 11 Dec 2026 comes
first), "done" splits in two: an instance can
finish (a per-instance terminal) while its world runs on, and the world's episode ends on a world
terminal or a cut.

> **Open question for John:** when an agent instance finishes mid-episode, does it leave the
> world (presence false), stay as a brainless group, or wait? This fixes what presence means in
> VFS.md §9.2.

> **John's ruling (12 Dec 2026, CHANGES.md q7):** What happens to an agent instance that finishes mid-episode is a required setting per agent group, with no default. The first option built is "leaves": presence goes false until the episode ends, and capacity stays fixed. Staying brainless and waiting stay on the list as later options.

## 3. Measures (target, not built)

A **measure** is a declared quantity read **outside** the simulation: by evaluation, comparison,
selection and curriculum. It is not visible to agents and never enters a reward unless the pack
writes it into the drive itself.

VFS.md §10.1 draws the line this rests on:

| | In-world reduction | Experiment measure |
| --- | --- | --- |
| Reduces over | instances of a group in one world | worlds, episodes or runs |
| Visible to agents | yes, if a variable exposes it | never |
| Lives in | VFS expressions (`mean_over(...)`, VFS.md §10.2; q27) | this document |
| May cross worlds | never (S1 isolation holds) | yes, by design |

John's example, "average health of every living agent in the box", is both: inside one world it
is an in-world reduction (`mean_over(villager, health, where: alive, empty: 0.0)`); across the
batch it is a measure. Under S1 each box holds one agent, so the in-world form is just that
agent's health and the batch-wide mean is a measure.

*Not built yet: q27 rules general filtered `*_over` reductions (`where:`, `empty:`) first. Main
00f971ec instead has `sum_agents`, `min_agents`, `max_agents`, `mean_agents`, `any_agents` and
`all_agents` (landed 13 Dec against q27; `world/expression/functions.py:1602-1638, 2092-2151`),
admitted only in global expressions and global- or affordance-target rules, with no `where:` or
`empty:`. They are to be replaced by the filtered `*_over` reductions. Under S1 each equals its
argument.*

> **Proposal (not decided):** a `measures:` declaration, each entry with
>
> - a **source**: a terminal outcome (which fired, success rate), an episode statistic of a
>   variable or expression (final value, mean over ticks, ticks to a terminal), a drive term's
>   episode sum, or an in-world reduction;
> - an **aggregation** across worlds and episodes (mean, median, IQM, rate) with an explicit
>   window;
> - an explicit **empty value** where the aggregation over nothing is undefined (no hidden
>   default);
> - a **direction** (higher or lower is better) when the measure is used to rank.
>
> Measures are computed at each batch commit from lane outcomes and final world state (RUNTIME.md
> §13.3), published beside the per-world outcomes, written to the metrics database, and stamped
> into evaluation reports. They are hashed as user settings (§5): changing a measure changes what
> you look at, not the world.

```text
measures:
  money_rate:       {source: {terminal: rich, stat: rate}, aggregate: {over: last_100_episodes, by: mean}, better: higher}
  ticks_to_rich:    {source: {terminal: rich, stat: ticks}, aggregate: {over: last_100_episodes, by: median}, empty: null, better: lower}
  group_health:     {source: {expression: "mean_over(villager, health, where: alive, empty: 0.0)", stat: final}, aggregate: {by: mean}, better: higher}
```

> **Open question for John:** are measures part of the experiment (user settings) or of the
> world (define)? COMPILER.md §11.2 asks the same of `terminals` and `drive`.

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q16):** Drive and terminals are define tier; measures are user settings. With q15 and q55, the drive's term list is define and its weights are user-tier fields that a CAC step may drift.

The rulings on q16, q19, q20 and q55 all read declared measures, so a measures declaration is
decided in principle; the shape sketched above (source, aggregation, empty value, direction) is
not itself ruled. *(target, not built: no measures family at 00f971ec)*

## 4. Comparing experiments (target, not built)

"Compare it against another one of a similar design" needs three things the code doesn't have.

1. **Knowing what differs.** Two experiments are "of similar design" when their identities differ
   only in declared places. The compiler already computes per-family hashes
   (`universe/families.py`; COMPILER.md §9). A comparison starts by listing which families' hashes
   differ: "same world, different drive" or "same world and drive, different brain".
2. **A cohort.** Each side is run over a declared set of seeds and worlds, so the comparison is
   between distributions, not between two lucky runs. John's ruling (12 Dec 2026): the evaluation worlds are a held-out set declared once per experiment and shared
   by every compared run, not inherited from each run's training roster (RUNTIME.md §10). `policy_evaluation.py` already names this
   as the missing piece ("that needs a declared cohort", `:15-16`). *Not built yet: at 00f971ec
   evaluation scores the checkpoint's training roster (`demo/policy_evaluation.py:108-115`), so it
   is not held out; the learning check (#125) is scored the same way.*
3. **A report on declared measures.** Each measure per side, with spread and the seeds used, and
   a plain verdict only where the spread allows one.

> **Proposal (not decided):** a `compare` command over two or more run directories (or packs plus
> a cohort declaration) that:
> refuses when the sides' measures are not the same declarations; prints the family-hash diff;
> runs or reads the declared evaluation per side; reports each measure with its spread. Brain
> scoping (AGENTS.md §4, step A) gives a second form: two brains bound to halves of one run's
> worlds, compared under identical physics in one go.

With several agents per world first (John, 11 Dec 2026), brain-vs-brain within one run waits for
step A, which follows step B. Run-vs-run is therefore the comparison that can exist first, and
the one the reference experiments can use until several brains land.

> **Open question for John:** given that order, should run-vs-run comparison be built alongside
> step B, or wait until both forms can ship together?

> **John's ruling (12 Dec 2026, CHANGES.md q20):** A minimal run-against-run comparison (one declared measure, the experiment's held-out worlds from q56) is built right after the evaluator fix, not left for brain-against-brain.
> *Not built yet: there is no compare command at 00f971ec; the learning check compares its arms in
> its own harness (`scripts/learning_check/`).*

## 5. Settings tiers and no hidden defaults

### 5.1 The rule

Every setting lives in exactly one of three tiers (John):

1. **define**: "just the physics of the world";
2. **operator config**: "stuff you probably shouldn't change but might anyway";
3. **user-level settings**.

Nothing is filled in silently. A value the author did not write must come from a tier the author
can see and name.

### 5.2 Where it stands

There is no tier mechanism in code. Every setting is a pack declaration, layered only as pack
default versus level replacement. Enforcement is partial (COMPILER.md §11.1): unknown keys are
refused, required fields have no default, and a source lint counts defaults across the whole
package (`.defaults-ratchet`, 353 at 07b865072; 324 at 00f971ec). The lint cannot see annotated
Pydantic field defaults, and it blanket-waives the config DTO files authors write against. Hidden
defaults an author can reach today include affordance `costs` and `costs_per_tick` (empty), a
custom action's `source_affordance` and `writes`, and a rule write's `phase`, `priority` and
`telemetry_label` (REFERENCE_EXPERIMENTS.md, "Hidden defaults met along the way";
COMPILER.md §11.1). BAC.md §2.2 flags the fixed q-head (LayerNorm + ReLU, no declarable knob) as
a hidden default in the brain. *Landed since (#121, 00f971ec):* affordance `costs`,
`costs_per_tick` and `opening_hours` are deleted and refused with the authored spelling that
replaces each (`config/affordances_v2_config.py:36-40`), so those defaults are gone. Still
reachable at 00f971ec: a custom action's `source_affordance=None` and `writes=[]`
(`config/actions_config.py:37,44`), item and rule defaults, and the q head's fixed activation,
layer norm and dropout (q57, not built).

> **John's ruling (12 Dec 2026, CHANGES.md q18):** the compiler, not a lint, enforces no hidden
> defaults. *Not built yet: at 00f971ec it is still the source lint
> (`scripts/no_defaults_lint.py`, `.defaults-whitelist.txt`).*

COMPILER.md §11.2 has a first mapping of families onto tiers; it is a proposal.

> **Open question for John:** is a tier a property of a family, of a field, or of a file the
> user is given? `curriculum` mixes physics (enabled actions, clock) with user settings (vision,
> step cap), which suggests per field.

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q15):** A tier is a property of each field. Operator config may live outside the pack (decided 12 Dec 2026): it describes the machine rather than the experiment, and every value is recorded in the run record.

### 5.3 Starters (target, not built)

Brain, learner, evaluation and run need 44 required values in the high-school pack, none of
which a student understands (REFERENCE_EXPERIMENTS.md §1). A default would break the rule. An
explicit, named starter does not.

> **Proposal (accepted in q17, below):** a starter is a template (PRIMITIVES.md §4) for operator config: a
> named, versioned fragment the pack selects in one line (`learner: {starter: small_dqn_v1}`).
> The compiler expands it, records the expansion in the artifact, hashes the expanded values,
> and `inspect` shows every one. Overriding a field is writing it. The alternative is a command
> that writes the full files into the pack for the student to read and edit.

> **Open question for John:** named starters expanded at compile, or files written into the
> pack, or both?

> **John's ruling (12 Dec 2026, CHANGES.md q17):** Both: a pack selects a named, versioned starter in one line, which the compiler expands, records in the artifact and shows in `inspect`; and a command writes the starter's full files into the pack for a student to see and edit. This is the shorter on-ramp.

## 6. Evolution in the box (target, not built)

Users never write Python, so any genetic or evolutionary manipulation has to be a built-in,
declared primitive. `population/base.py:4-5` promises "Pareto frontier tracking" and "genetic
reproduction"; nothing implements either.

The operator set below is ruled (q21: built after per-brain learners). The split between training
and selection signals is the rest of this section's proposal; q50 keeps evolution's operators out
of CAC.

> **Proposal (not decided):** separate the two signals.
>
> - The **training signal** is each agent's reward from the drive. The learner optimises it.
> - The **selection signal** is a declared measure (§3), such as group health. Evolution ranks
>   brains on it.
>
> A brain can then learn from its own reward while being selected on group fitness, and a pack
> that wants the two to be the same says so explicitly.

> **Proposal (accepted in q21, below):** a minimal operator set, all declared, all seeded:
>
> | Operator | Declaration |
> | --- | --- |
> | Fitness | a named measure (§3), with its direction |
> | Selection | `tournament: {size: k}` or `truncation: {keep_fraction: f}`; Pareto ranking when several measures are named |
> | Elitism | `elites: n` copied unchanged |
> | Mutation | `weight_noise: {std: s}` on the copied brain's parameters |
> | Generation | every `g` batch episodes |
> | Reset on replace | whether a replaced brain gets a fresh optimizer and replay (explicit) |
>
> Crossover is left out of the minimal set: averaging two networks' weights rarely works without
> alignment, and it can be added later as another declared operator.

The runtime proposal puts the generation boundary at the batch commit, the one point where every
state is settled and checkpointable, and records ranks, parents and mutation seeds in the
checkpoint and metrics database (RUNTIME.md §13.4). It needs per-brain identity and checkpoints
(BAC.md §4.2) and so depends on AGENTS.md §5 step A, which comes after several agents per world
(John's ruling, 11 Dec 2026). A single brain over several agents has nothing to select between,
so evolution starts no earlier than step A.

> **Open question for John:** is this the right minimal set, and does evolution come before or
> after per-brain learners?

> **John's ruling (12 Dec 2026, CHANGES.md q21):** The evolution set is right (tournament or truncation selection, an elitism count, weight-noise mutation, fitness = a declared measure), and it is built after per-brain learners.

## 7. Changing the experiment during a run (target, not built)

Changing an experiment while it runs (staged curriculum, self-play snapshots, rotating brains,
adding agents and affordances) is its own subsystem, **CAC, Curriculum as Code**, a sixth pillar
(q45), in [CAC.md](CAC.md). That document holds the drift plan (stages and controls), what can and cannot
drift, how the compiler checks every stage, and how each step is recorded so a run stays
comparable and resumable. Its triggers read the declared measures of §3, and evolution's
generation boundary (§6) is one of its triggers.

## 8. Reference experiments as the yardstick

> **Decided (q22, 12 Dec 2026):** three small experiments, each writable in 20 minutes once
> templates and starters exist, serve as the audit yardstick for every landing:
> **Schoolyard** (the high-school example), **Zyjkl** (one meter, 0-D, no survival) and
> **Stellaris-like** (several empires, competing brains, group measures), plus an A-against-B
> pair; they become packs compiled in CI. REFERENCE_EXPERIMENTS.md sketches each with a verdict
> per line, in the grammar of 07b865072. On that reading: Schoolyard is expressible with heavy
> friction, Zyjkl is expressible, Stellaris-like is blocked mainly by S1. *Not built yet: none is
> a pack at 00f971ec (only `configs/reference/model_pack`), and the sketches still use grammar
> removed on 12 Dec (`bars`, `costs`, `opening_hours`).*

## 9. Open questions for John (collected)

1. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): the front end's schema is generated from the family DTOs.** (CHANGES.md q23) Was: Should the front end's schema be generated from the family DTOs?
2. **Decided 12 Dec 2026 (John accepted the lean): what happens to an agent instance that finishes mid-episode is a required setting per agent group, with no default. The first option built is "leaves": presence goes false until the episode ends, and capacity stays fixed. Staying brainless and waiting stay on the list as later options.** (CHANGES.md q7) Was: When an agent instance finishes mid-episode, what happens to it?
3. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): drive and terminals are define tier; measures are user settings. With q15 and q55, the drive's term list is define and its weights are user-tier fields that a CAC step may drift.** (CHANGES.md q16) Was: Are measures part of the experiment (user settings) or the world (define)?
4. **Decided 12 Dec 2026 (John accepted the lean): a minimal run-against-run comparison (one declared measure, the experiment's held-out worlds from q56) is built right after the evaluator fix, not left for brain-against-brain.** (CHANGES.md q20) Was: Build run-vs-run comparison alongside step B, or wait to ship it with brain-vs-brain? (Brain-vs-brain
   needs step A, which now comes after step B.)
5. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): a tier is a property of each field; operator config may live outside the pack, with every value recorded in the run.** (CHANGES.md q15) Was: Is a tier a property of a family, a field or a file?
6. **Decided 12 Dec 2026 (John accepted the lean): both: a pack selects a named, versioned starter in one line, which the compiler expands, records in the artifact and shows in `inspect`; and a command writes the starter's full files into the pack for a student to see and edit. This is the shorter on-ramp.** (CHANGES.md q17) Was: Starters as named fragments expanded at compile, files written into the pack, or both?
7. **Decided 12 Dec 2026 (John accepted the lean): the evolution set is right (tournament or truncation selection, an elitism count, weight-noise mutation, fitness = a declared measure), and it is built after per-brain learners.** (CHANGES.md q21) Was: Is the proposed evolution set right, and does it come before or after per-brain learners?
8. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): the three reference experiments become packs compiled in CI, as the remediation's yardstick, and an A-against-B pair is added.** (CHANGES.md q22) Was: Are the three reference experiments the right yardstick (REFERENCE_EXPERIMENTS.md asks whether
   to add an A-against-B pair)?
9. Changing a running experiment by hand, and which settings a control may change: moved to
   CAC.md §9.

## 10. Related

- AGENTS.md: the agent model, brain bindings, the path from S1
- CAC.md: Curriculum as Code, changing the experiment during a run
- PRIMITIVES.md: primitives and templates; starters are templates
- VFS.md §10: in-world reductions with filters
- BAC.md §4: brains as bindable units; training vs selection signal
- RUNTIME.md §7, §13: the completion clock, group signals, the generation boundary
- COMPILER.md §9, §11: identity hashes; how "no hidden defaults" is enforced
- REFERENCE_EXPERIMENTS.md: the three yardstick experiments
- EXPORT.md: taking a trained model out of Hamlet
