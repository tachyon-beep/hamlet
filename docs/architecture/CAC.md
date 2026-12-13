# Curriculum as Code (CAC): the drift plan

Document date: 2026-12-11, updated 2026-12-13 for main 00f971ec.
Status: Decided design. Rulings are John's, 11-13 Dec 2026, numbered as in
[OPEN_QUESTIONS](OPEN_QUESTIONS.md) (decisions log: [CHANGES](CHANGES.md)).
New document. John ruled CAC a sixth pillar with its own compile step and record (q45), and ruled
its limits (q47), capacity (q48), hand changes (q49), its relation to evolution (q50), its tier
(q51), reward drift (q55) and the level fold (q46). None of CAC itself is built. The shape of the drift
plan (§2), the stage checks (§5) and the provenance record (§6) stay **proposals** where no ruling
covers them.

File:line evidence cites main 07b865072 (11 Dec) unless it names 00f971ec. *Landed since*
notes mark what PRs #121-#125 changed on 12-13 Dec; where a note and older text disagree,
the note is current.

This document describes a sixth subsystem beside UAC and BAC: **CAC, Curriculum as Code** (John's
name, 11 Dec 2026, "to go with UAC and BAC"; an earlier draft called it EAC). UAC says what the
world is, BAC says how a brain thinks and learns, and CAC would say **how the experiment changes
while it runs**. It supersedes today's `curriculum/` module, whose `StaticCurriculum` never leaves
its first stage. EXPERIMENTS.md keeps measures, "done", comparison, settings tiers and evolution;
it points here for anything that changes during a run.

---

## Status

| Capability | Status | Evidence |
| --- | --- | --- |
| A run's configuration changing after launch | Not built: a run executes one compiled level, fixed at launch | RUNTIME.md §2; COMPILER.md §8.3 |
| Staged curriculum (today's `curriculum/` module, which CAC supersedes) | Not built: `StaticCurriculum` never leaves stage 0 | `curriculum/static.py:12-16`; `curriculum/factory.py:6-8`; RUNTIME.md §7 |
| Present/absent slots in the observation (room to add things without a new layout) | Built | every token row leads with a presence lane (`universe/dto/token_spec.py:415`); an affordance outside `enabled_affordances` publishes presence 0 (`:1348`) |
| Several agents per world | Not built (S1) | AGENTS.md §2, §5 |
| Resume across a change of identity | Not built: every identity mismatch is refused | `training/checkpoint_utils.py:598-632`; VFS.md §8 |
| Drift plan, triggers, actions, stage checking | Target, not built (pillar ruled q45; plan shape a proposal) | this document |
| Level fold: one `level.yaml` per level (q46) | Ruled, not started | 00f971ec: 80 `curriculum.yaml` files under `configs/`, no `level.yaml` |

---

## 1. Why a subsystem

John: "the user should be able to create an experiment level ... drift plan - 'first the world
starts off with 5 people and then the 'EAC' system manages self play, rotates brains, adds more
agents and affordances", then: "actually, 'CAC' curriculum as code to go with UAC and BAC". Earlier the same day, on frozen self-play opponents: "that is actually
a metacapability I didn't think of - experiment level control that lets you vary the config in
real time".

Three things that are separate today, or missing, are the same mechanism:

- **Curriculum:** move to a harder level when the agent is ready. Today the curriculum is a clock
  with one stage (RUNTIME.md §7).
- **Self-play:** freeze the brain's current version into an opponent pool now and then
  (AGENTS.md §4.1).
- **Growth and rotation:** start with five people and add more; rotate which brain drives which
  agents; open new affordances.

Each is "when something is true, change something", applied to a running experiment. If each were
built separately there would be three schedulers, three provenance records and three resume
paths. CAC is the proposal to build one, under the name the pack already half uses.

### 1.1 What "curriculum" means today

The word is already in the code twice, and neither is a plan:

- **A level-scoped `curriculum` family** (`levels/<level>/curriculum.yaml` in
  `configs/default_curriculum`) holds a level's enabled actions and affordances, vision, day
  length and step cap (UAC.md §3). It is the *content* of one stage, not a schedule.
- **The `curriculum/` module** builds `StaticCurriculum` only (`curriculum/factory.py:6-8`), a
  completion clock whose stage is always 0 and which reads survival time (RUNTIME.md §7;
  EXPERIMENTS.md §2).

The demonstration pack's five levels (`L0_0_minimal` to `L3_temporal_mechanics`) read like
curriculum stages, but a run names one level at launch and never moves.

> **Proposal (accepted as a pillar in q45, §1.1 end):** CAC is a sixth subsystem alongside UAC and BAC: a pack-level
> `curriculum` plan, compiled and hashed like the other families, that names the stages and the
> controls that move between them, and is read by the runtime at batch-episode boundaries. It
> replaces the `curriculum/` module.

> **John's ruling (11 Dec 2026):** fold today's level-scoped `curriculum` family into the level,
> so `curriculum` means only the CAC plan. Two families with one name would confuse authors.

> **John's ruling (11 Dec 2026):** **one `level.yaml` per level.** The fields move, unchanged, into
> a level-scoped `level` family (`levels/<level>/level.yaml`): `episode.time_limit`,
> `enabled_affordances`, `enabled_actions`, `active_vision`, `vision_range`, `active_temporal` and
> `day_length` (`config/curriculum_config.py:42-112`). A student or a front end then finds all of a
> level's own settings in one place. A stage of the plan names a level and overrides only what the
> plan changes.

**Migration (not done).** Every existing pack has to move: the repo held 72 `curriculum.yaml`
files across `configs/` at 07b865072 (five in `configs/default_curriculum`, five in each
`bac_remediation` pack, the rest in test and trial packs). At 00f971ec it holds 80 and no
`level.yaml` (five in `configs/default_curriculum`, 68 in `configs/test`, the rest one each in
single-level packs); the fold has not started. The `curriculum` family name, its DTOs
(`config/curriculum_config.py`), the clock-period reference resolved at parse (COMPILER.md §2,
stage 1, lowered by `universe/clocks.py`) and the family registry entry (`universe/families.py`) all change with
it, and the family hash moves (STATUS.md §3, deleted in #125, called a hash move free while no
checkpoints exist; under John's no-backward-compatibility policy, HLD.md §1, the packs move in one step with no old-format support).
The demonstration pack's name, `default_curriculum`, stays for now: John plans to rationalise all
the packs later ("we'll rationalise all those later on anyway"), and its name is part of that
cleanup.

> **Open question for John:** a pillar of its own, or a part of EXPERIMENTS.md? It is a pillar if
> the drift plan needs its own compiler stage and runtime component; otherwise it is a section.

> **John's ruling (12 Dec 2026, CHANGES.md q45):** CAC is a sixth pillar, with its own compile step (every stage compiled) and its own record.

## 2. The drift plan (target, not built)

> **Proposal (not decided):** a drift plan is a list of **stages** and **controls**.
>
> - A **stage** is a named configuration the run can be in: which level, how many instances of
>   each group are present, which affordances are enabled, which brains are bound to what.
> - A **control** is a trigger and an action, both built-in primitives, so nobody writes Python.

| Part | Candidates |
| --- | --- |
| Trigger | a declared measure (EXPERIMENTS.md §3) crossing a threshold, sustained for a declared window; every `n` batch episodes; at the generation boundary (EXPERIMENTS.md §6); entering a stage |
| Action | move to a named stage; add or remove instances of a group (up to its capacity); enable or disable an affordance; freeze a brain into its opponent pool; rebind brains (rotate); change a declared setting that no identity hash covers, such as an epsilon schedule (a drive term's weight moves the drive hash, so it is outside the envelope, §3) |

John's example, sketched:

```text
curriculum:                 # pack-level plan (CAC)
  stages:
    start:    {level: village, present: {villager: 5}, affordances: [bed, job]}
    crowded:  {level: village, present: {villager: 12}, affordances: [bed, job, market]}
  controls:
    - when: {every_batch_episodes: 50}
      do:   {freeze_into_pool: villager_brain}          # self-play snapshots
    - when: {every_batch_episodes: 200}
      do:   {rotate_bindings: [villager_brain, rival_brain]}
    - when: {measure: mean_health, above: 0.8, for_episodes: 20}
      do:   {go_to_stage: crowded}                      # add agents and an affordance
```

A staged curriculum in the old sense is then a plan whose controls move between levels (the
demonstration pack's L0 to L3 would become stages of one run), and `StaticCurriculum` is replaced
by CAC rather than built out as its own stage machine.

The single-run plan is the minimum. A plan never runs code, never reads anything the experiment
did not declare, and never changes a setting the user did not name in it.

## 3. What can drift: the limits (target, not built)

John: "we use embeddings so we can be fast and loose with observations (but obviously there's
some limits to that)". The observation is a set of typed tokens, each row with a presence lane,
pooled by a token-set encoder (BAC.md §5). That is what lets the number of things in a world vary
without a new network. It does not make everything changeable. Reading the token spec and the
identity checks, the limits fall into three bands:

| Change | Within the compiled envelope? | What it touches |
| --- | --- | --- |
| More or fewer instances of a group, up to its compiled capacity | Yes | presence lanes only; no hash moves (*inferred*: today only items spawn at run time, but agents and affordances use the same presence mechanism) |
| Enabling or disabling a declared affordance | Yes | presence; an affordance outside `enabled_affordances` already publishes presence 0 (`token_spec.py:1348`) |
| A setting that is not part of any identity hash, such as an epsilon schedule | Yes | provenance only |
| More instances than the compiled capacity | No | token capacity, so `layout_hash`; flat brains break (they need the same `layout_hash`, BAC.md §4.2) |
| A drive term's weight | Yes, as a declared step (John's ruling, 12 Dec 2026, after this table); refused today until built | the drive's family hash today; once built, the term list is the contract and weights are recorded drift |
| A new variable, token type or payload schema | No | `token_type_schema_hash`, the token-network transfer contract (VFS.md §8) |
| A new action, or a changed action set | No | `action_schema_hash`, and the head's width: today's head scores a fixed list of compiled actions (BAC.md §2.2) |
| A different level | Depends | inside the envelope if the levels share the token type schema, action set and capacities; otherwise it is a transfer, not a drift |

Two softer limits are known from the code:

- **Mean pooling dilutes as counts grow.** The compiler already prints an advisory when a `mean`
  pooled type can exceed 64 tokens (`MEAN_CENSUS_ADVISORY`, `token_spec.py:132-134`; `:120` and
  `:2068-2077` at 00f971ec). A plan that grows a group past that should get the same advisory at
  compile; attention pooling is the usual answer. *Landed since (#121, 00f971ec):* a linear row
  encoder under mean pooling is stamped `sums_only` for every token type with two or more slots,
  and the stamp is recorded in every run record a comparison reads
  (`universe/compilers/observation.py:250-260`), so a plan's envelope check can read it.
- **Some capacities refuse rather than truncate**, such as the five-entry effect summary
  (`EFFECT_SUMMARY_K`, `token_spec.py:128-130`). A plan cannot drift past them. *Landed since
  (00f971ec):* `EFFECT_SUMMARY_K` was removed in #121 (the landing that gave effects their own identity table);
  #125 caps `max_active_effects` at 64 per scope at compile (`universe/validation/limits.py:27,74-79`),
  which is now the effect bound a plan cannot pass.

> **Proposal (accepted in q47, below):** CAC states its limits as one rule: **a drift plan may change
> anything inside the experiment's compiled envelope, and nothing that moves the brain's
> contract** (`token_type_schema_hash`, `action_schema_hash`, and for flat brains `layout_hash`).
> A change that would move a contract hash is refused at compile, or, if the experiment says so
> explicitly, treated as a transfer to a new identity (§5).

> **Open question for John:** is that the right line? The alternative is to allow contract
> changes and let the brain adapt (new token types meeting an untrained embedding), which is what
> "fast and loose" might mean, at the cost of resume and comparison.

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q47):** A drift plan may change anything inside the compiled envelope and nothing that moves the brain's contract hashes.

> **Note (triage of the Gemini review, 11 Dec 2026):** a change inside the envelope can still change the task. Enabling an affordance or
> adding instances changes what follows an action, so replay then holds transitions from the old
> stage. Nothing in this proposal says whether replay is kept or cleared at a stage change; under
> the no-hidden-defaults rule that would be a declared choice per control (`retain` or `clear`),
> with no default.

> **John's ruling (12 Dec 2026, accepting the proposal of 11 Dec):** a reward weight may change
> during a run. Allowed only as a **declared CAC step**, with guards:
>
> - the weight is a declared drive parameter changed by a named control and recorded like any
>   other step, never a global variable rewritten behind the drive's back (that route would hide
>   the change from the drive's identity);
> - replay stores reward **per drive term**, so stored transitions are rescored with the new
>   weights when the change lands, instead of training on returns paid under the old weights;
> - the change is a **ramp** over a declared number of batch episodes, not a step, so value
>   estimates are not knocked over at once;
> - progress is judged by a **declared measure** (EXPERIMENTS.md §3), never by episode return,
>   because return changes meaning when the weights change;
> - the drive's list of terms stays fixed; only weights move. The table above would then read:
>   the term list is part of the brain's contract, weights are recorded drift.
>
> Traps that remain: a run with drifting weights compares with a fixed-weight run only by
> measure; a potential-shaping term whose weight ramps is not policy-invariant during the ramp;
> per-term replay storage costs memory; and resume must take the current weight from the run
> record (§6, "resume replays the record") rather than the pack.
>
> *Not built yet (q55): at 00f971ec replay stores one scalar `rewards` column
> (`training/replay_buffer.py:41`), per-term reward is telemetry only, and there are no weight
> fields or drift steps.*

> **Draft addition (Gemini follow-up, 12 Dec 2026; not yet seen by John):** a drift step also
> refreshes the priorities of existing prioritised-replay rows, which were scored under the old
> weights. New rows already enter at top priority (`prioritized_replay_buffer.py:522, 560`), so a
> newly up-weighted term is not starved; this is a tidy-up, not a blocker.

> **Note (triage of the Gemini review, 11 Dec 2026):** "a different level ... otherwise it is a transfer" leans on `transfer_artifact`,
> which today refuses a `flat_mlp` encoder and any difference in drive, action set or curiosity
> horizon before `parameter_policy` is consulted (`training/transfer.py:71-87, 328-334`; BAC.md
> §2.10). The demonstration pack's levels use `flat_mlp` (`configs/default_curriculum/brain.yaml:4`)
> and differ in drive, so none of them could transfer to another today. *Landed since (#124,
> 00f971ec):* transfer now names its level, and the receiving brain must be that level's own
> (`brain_hash` check, `training/transfer.py:338`); `configs/default_curriculum/brain.yaml` still
> declares `flat_mlp`.

## 4. Capacity: declared maximum or created at run time

Adding agents or affordances mid-run needs room for them. This is the open question already in
AGENTS.md §7 (q2) and VFS.md §9, seen from CAC:

- **Declared maximum at compile.** Every group's capacity is the most any stage of the plan can
  need. The compiler computes it from the plan (§5), the token layout and checkpoint shapes are
  fixed for the run, and drift only flips presence. This keeps resume and comparison exact.
- **Created at run time.** Instances beyond any declared cap. Every growth step moves
  `layout_hash` and checkpoint shapes, so resume, replay and flat brains all have to cope with a
  changing shape.

> **Proposal (accepted in q48, §9):** a declared maximum, derived from the plan rather than written twice.
> A stage that needs twelve villagers makes the compiled capacity twelve; the start stage marks
> five present.

## 5. The compiler checks every stage (target, not built)

Today each cached artifact already holds every level of the pack, but a compile is run for one
primary level, which sets the namespace for pack-wide checks, and a run executes that one level
(COMPILER.md §8.2-8.3; RUNTIME.md §2). Nothing checks that one level can follow another. A drift
plan that compiles at the start can still reach a stage that cannot work. One artifact per pack
with every level addressable (issue #19, COMPILER.md §8.3) is the natural base for CAC.
*Landed since (#124, 00f971ec):* one artifact per pack is built. `primary_level` is gone;
`UniverseCompiler().compile(pack, *, use_cache, write_cache)` compiles every level into one
`CompiledUniverse` (`universe/compiler.py:143`), each level carries its own `brain_hash`, and
pack-scope operands are checked per level and must agree. A run still executes the one level it
names at launch; checking that one stage can follow another is still CAC's to build.

> **Proposal (the "every stage compiled" part accepted in q45; the steps below are not ruled):**
> the compiler compiles **every stage** of the plan, not only the first:
>
> 1. each stage compiles on its own as a level would;
> 2. the envelope is computed: the maximum capacity of every group and token type across stages;
> 3. every stage is checked against the brain contract of the stage before it (§3), so each
>    control's action either stays inside the envelope or is a declared transfer;
> 4. every trigger reads a declared measure that exists in the stage it can fire in;
> 5. the plan's hash, including stages and controls, joins the run identity.
>
> `check` (UAC.md) would add the soft cases: triggers that can never fire, stages never reached,
> mean-pooled groups that grow past the advisory.

## 6. Provenance, resume and comparison (target, not built)

Every drift step has to be recorded, or a run that drifted cannot be resumed or compared.

> **Proposal (not decided):**
>
> - **Changes land only at batch-episode boundaries**, the one point where all state is settled
>   and checkpointable (RUNTIME.md §8.2), and where the generation boundary already sits.
> - **Every firing is recorded** in the checkpoint and the metrics database: the trigger, the
>   values it read, the action, the stage before and after, the batch episode.
> - **Resume replays the record and does not re-decide.** A resumed run takes the stage it was in
>   from the checkpoint and fires nothing twice.
> - **Identity becomes a chain.** Today `assert_checkpoint_identity` refuses any mismatch, with no
>   override (`training/checkpoint_utils.py:598-632`). Inside the envelope nothing moves, so this
>   holds. A declared transfer step records the identity before and after, and resume checks the
>   checkpoint against the identity of the stage it was taken in.
> - **Comparison compares plans.** Two runs compare cleanly only if their plans match, or the
>   comparison names the difference (EXPERIMENTS.md §4).

## 7. Changing a run by hand

> **Open question for John:** should a person be able to change a running experiment by hand
> (from the CLI or a future front end), and if so, how? The plan above covers only declared
> controls. A manual change would at least have to be logged as an event in the same provenance
> record, applied at the next batch-episode boundary, held to the same envelope, and marked so a
> comparison knows the run was touched by hand.

> **John's ruling (12 Dec 2026, CHANGES.md q49):** Yes: a person may change a running experiment by hand, logged as a manual stage in the run record, and the run is marked hand-steered so it is not compared as if it were not.

## 8. Where CAC sits among the others

| Subsystem | Owns | CAC's relation |
| --- | --- | --- |
| UAC | the world: variables, affordances, rules, terminals, drive | CAC moves between UAC configurations; it never defines world physics |
| BAC | brains and learners | CAC freezes, rotates and rebinds brains; BAC defines what a brain is (BAC.md §4) |
| AGENTS.md | instancing and bindings | CAC changes how many instances are present and which bindings hold |
| EXPERIMENTS.md | measures, done, comparison, tiers, evolution | CAC's triggers read measures; evolution's generation boundary is an CAC trigger |
| Compiler | one frozen artifact | the artifact holds every stage and the envelope (§5) |
| RUNTIME.md | executing a run | CAC is read at each batch-episode boundary |

> **Open question for John:** should evolution (EXPERIMENTS.md §6) move into CAC as well? Its
> selection step is a control that fires at the generation boundary.

> **John's ruling (12 Dec 2026, CHANGES.md q50):** No: evolution's selection operators stay their own (EXPERIMENTS.md §6); CAC may schedule generation boundaries.

> **Open question for John:** which tier do drift plans belong to? Most of a plan is user
> settings, but a stage that changes a define (the world's physics) is a different world; should
> a plan be allowed to do that only when the experiment says so explicitly (EXPERIMENTS.md §5)?

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q51):** Drift plans are user tier, and no stage may change a define. Drive weights are user-tier fields (q16), so reward drift (q55) is not a define change.

## 9. Open questions for John (collected)

1. **Decided 12 Dec 2026 (John accepted the lean): CAC is a sixth pillar, with its own compile step (every stage compiled) and its own record.** (CHANGES.md q45) Was: CAC as a sixth subsystem, or a section of EXPERIMENTS.md?
2. ~~Today's level-scoped `curriculum` family?~~ Decided 11 Dec 2026: fold it into one
   `level.yaml` per level, so `curriculum` means only the plan (§1.1). The `default_curriculum`
   name waits for the later rationalisation of all packs.
3. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): a drift plan may change anything inside the compiled envelope and nothing that moves the brain's contract hashes.** (CHANGES.md q47) Was: Is the limit right: anything inside the compiled envelope, nothing that moves the brain's
   contract hashes? Or should contract changes be allowed, with the brain left to adapt?
4. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): as q6: a maximum fixed at compile, derived from the drift plan.** (CHANGES.md q48) Was: Capacity: a maximum derived from the plan at compile, or instances created at run time?
5. **Decided 12 Dec 2026 (John accepted the lean): yes: a person may change a running experiment by hand, logged as a manual stage in the run record, and the run is marked hand-steered so it is not compared as if it were not.** (CHANGES.md q49) Was: Should a person be able to change a running experiment by hand, and how is it logged?
6. **Decided 12 Dec 2026 (John accepted the lean): no: evolution's selection operators stay their own (EXPERIMENTS.md §6); CAC may schedule generation boundaries.** (CHANGES.md q50) Was: Should evolution move into CAC?
7. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): drift plans are user tier, and no stage may change a define. Drive weights are user-tier fields (q16), so reward drift (q55) is not a define change.** (CHANGES.md q51) Was: Which tier does a drift plan belong to, and may a stage change a define?

## 10. Related

- EXPERIMENTS.md §3 (measures that triggers read), §4 (comparison), §5 (tiers), §6 (evolution)
- AGENTS.md §3 (instancing), §4.1 (self-play and opponent pools), §5 (path from S1)
- BAC.md §4 (brains as bindable, freezable units), §5 (token observations)
- VFS.md §8 (identity hashes), §9 (groups and capacity)
- RUNTIME.md §7 (the curriculum clock), §8 (custody and resume), §13 (several agents and brains)
- COMPILER.md (stages, `check`)
