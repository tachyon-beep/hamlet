# Universe as Code (UAC)

Document date: 2026-12-11, updated 2026-12-13 for main 00f971ec.
Status: Decided design. Rulings are John's, 11-13 Dec 2026, numbered as in
[OPEN_QUESTIONS](OPEN_QUESTIONS.md) (decisions log: [CHANGES](CHANGES.md)).

File:line evidence cites main 07b865072 (11 Dec) unless it names 00f971ec. *Landed since* notes
mark what PRs #121-#125 changed on 12-13 Dec; where a note and older text disagree, the note is
current.

UAC is the world-rules pillar: what exists in a world, how it changes each tick, how an episode
ends and what is paid. It is one of the five high-level designs (VFS, BAC, UAC, Strata and the
compiler). Everything else in the repository is the kit that runs, trains, records and compares
the experiments these declarations describe.

This document says what UAC is for, what is built, what parses but does nothing, and what is
still target design. It routes to the schema pages in `docs/config-schemas/` for field-level
detail and does not restate them. Where this document and the source disagree, the source wins.
`README.md` is the status authority for what ships, and this document follows its statuses.

Related documents: `VFS.md` (the type system and runtime UAC compiles to), `STRATA.md` (space),
`BAC.md` (brain and learner), `COMPILER.md` (how a pack becomes an artifact), `AGENTS.md` (the
agent model and brain binding), `EXPERIMENTS.md` (measures, "done", comparison and the settings
tiers), `RUNTIME.md` (environment, effects and items at run time, custody) and
`REFERENCE_EXPERIMENTS.md` (the reference experiments in today's syntax).

---

## Status at a glance

| Capability | Status | Evidence (main 07b865072 unless it names 00f971ec) |
| --- | --- | --- |
| Declaration discovery by wrapper key and scope (pack root vs `levels/<id>/`), no filename reader | Built | `universe/declarations.py:166` (`DeclarationStore.discover`); family registry `universe/families.py:317`; pack-scope level families landed in #80 |
| One variable store: scopes `global`, `agent`, `item`, `affordance`; access policy; lifetime; bounds | Built | #114; `vfs/schema.py:48` (`VariableScope`); `docs/config-schemas/variables.md` |
| Meters are bounded `agent` variables and nothing more; rates and cascades are `rules`, lethal bounds are `terminals` | Built (#121) | *Landed since (#121, 00f971ec):* the `bars` family is refused, naming where its content went (`universe/declarations.py:23-29`); there is no `meter` token (`universe/dto/token_spec.py:122`) |
| One checked expression language, with run-time domain errors | Built | #91; `world/expression/checked.py:135` (`check_expr`), `world/expression/domain.py:9` (`ExpressionDomainError`) |
| Custom actions with writes; `when` and `available_when` legality | Built | #80; `universe/compilers/legality.py:104` |
| `rules`: per-tick condition-gated writes at named phases | Built; shipped packs use it since #121 | #91; `families.py` (`rules` entry); `vfs/transition_graph.py:25-39`; `vfs/transition_schedule.py:283-285`. *Landed since (#121, 00f971ec):* 69 `rules:` declarations under `configs/`, including `configs/default_curriculum/rules.yaml` |
| Terminals as the only fact about how an episode ends | Built | `universe/compilers/terminals.py:131` (`lower_terminals`); env step `environment/vectorized_env.py:1532-1536` |
| Drive (DAC): reward as `step`/`terminal`/`potential` terms plus weighted curiosity | Built | #81; `universe/compilers/rewards.py:549` (`lower_rewards`) |
| Affordances: multi-tick, `available_when`, `requires`, interaction pipelines | Built, with embodied limits (§8) | `config/affordances_v2_config.py:72-200`. *Landed since (#121, 00f971ec):* `costs`, `costs_per_tick` and `opening_hours` are refused, each naming the expression to write instead (`config/affordances_v2_config.py:35-39, 98-106`) |
| Effects: timed effects at four scopes with lifecycle hooks | Built; parts parse but are inert; no shipped level uses one | `effects/`; `universe/compilers/effects.py`; §5 |
| Items: pick up, use, drop, spawn rules, carried-item tokens | Built; parts parse but are inert; no shipped level uses one | `items/`; spawn modes #118; §6 |
| `check`: sample a world and report behaviour | Built | `universe/behavior_check.py`; `universe/__main__.py:331-361`. *Landed since (#121, 00f971ec):* it also reports rules, variables and `requires` that never did anything, observation ranges and token identity findings (`universe/__main__.py:380-444`) |
| Several agents in one world; agent/brain pairings; brain scoping | Target (not built) | S1 ruling ("Worlds are independent", `CONTRIBUTING.md`); see `AGENTS.md` |
| Filtered reductions across agents (`*_over` with `where:` and `empty:`, q27) and inventory predicates | Target (not built) | *Not built yet:* main 00f971ec has unfiltered `sum_agents` and family (`world/expression/functions.py:2092-2150`, landed 13 Dec in #123 against q27); they are to be replaced by filtered `*_over` reductions. No `has_item` or `count_items` |
| Token-schema hash move (meter token folded, `structure` token, hours into `available_when`) | Built (#121) | *Landed since (#121, 00f971ec):* `TokenType` is `self, affordance, agent, item, effect, variable_element, structure` (`universe/dto/token_spec.py:122`). The `structure` token has one slot per blocked cell with no cap, against q30 (§9) |
| Token identity v3: per-level twin rule and stamps, learned identity keyed by declaration, traits | Built (#121) | `universe/compilers/observation.py:240-292`; `config/trait_roles.py`; VFS.md §5.1 |
| `presentation`: the viewer's display, including its critical cue | Built (#121) | `config/presentation_config.py:91-105` (`critical_below`, `critical_above`) |
| Declared observation gates | Target (not built) | README "Intended" |

---

## 1. What UAC is

### 1.1 The define tier: "the physics of the world"

A Townlet pack is a set of YAML declarations. UAC owns the ones that state the world's physics:
its state (variables), its dynamics (meters, cascades, rules, effects), the things in it
(affordances, items), the actions and when they are legal, how an episode ends (terminals) and
what the experiment measures (drive). In the three settings tiers John set out (a **define** for
the physics of the world, **operator config** for "stuff you probably shouldn't change but might
anyway", and **user-level settings**), UAC is the define tier. `EXPERIMENTS.md` owns the full tier
design; `COMPILER.md` §11 maps today's families onto the tiers as a proposal.

> **Open question for John:** Is the drive (what the experiment measures) and the terminal list
> (what it calls done) part of the define tier, or part of the experiment that sits on top of a
> world? Today both are level-scope declarations in the same pack, hashed as resume gates like the
> physics (`universe/families.py`, `drive` and `terminals` entries), so the code does not
> distinguish them.

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q16):** Drive and terminals are define tier; measures are user settings. With q15 and q55, the drive's term list is define and its weights are user-tier fields that a CAC step may drift.

### 1.2 Where UAC sits among the pillars

| Pillar | Question it answers | Authored in | Document |
| --- | --- | --- | --- |
| Strata | Where can things be? Substrate family, rank, metric, movement; each level's arena | `stratum`, `arena` | `STRATA.md` |
| UAC | What exists and how does it change? Variables, meters, rules, affordances, effects, items, actions, terminals, drive | every other world family (§3) | this document |
| BAC | How does an agent decide and learn? Encoder, memory and head (`brain:`); algorithm, optimizer, loss, replay, cadence and exploration (`learner:`) | `brain`, `learner` | `BAC.md` |
| VFS | The typed state, observation and transition ABI that UAC compiles to | (no family of its own) | `VFS.md` |
| Compiler | Turns the pack into one frozen, hash-stamped `CompiledUniverse` | (no family) | `COMPILER.md` |

**UAC's ABI is VFS.** Every UAC surface reads and writes typed variables in the one store:
meters are bounded variables, observations are typed tokens over exposed state, rules and action
writes are VTC programs over variables, affordances, effects and items write variables, and the
drive reads them. There is no second ontology underneath. UAC is the authoring layer; VFS is its
type system and runtime.

### 1.3 No built-in survival

The engine has no notion of survival, death, health or money. Survival is the content of the
demonstration pack `configs/default_curriculum`, written through the same door as any other pack
(README; `docs/vision.md`, "The judge of success"). On a zero-dimensional stratum with one meter
called `zyjkl`, an experiment is only two declarations: what it measures (the `drive`) and what
it calls done (the `terminals`, plus the curriculum's step cap as a truncation).

What still leans on survival in code, so this is not yet fully true:

- The curriculum's completion clock adds `survival_time` (`curriculum/static.py:20`).
- Curiosity annealing (`adaptive_rnd`) is driven by survival variance
  (`exploration/adaptive_intrinsic.py`), and its authored settings are named
  `min_survival_fraction` and `survival_window` in the drive's `adaptive_config`.
- ~~Lethal flags on meters (`bars` `lethal_min`/`lethal_max`) are a survival-flavoured shortcut.~~
  *Landed since (#121):* the `bars` family is deleted; a lethal bound is an authored failure
  terminal (`configs/default_curriculum/terminals.yaml`), so the engine sees only terminals.

In 0.2.1 the curriculum, evaluator and TensorBoard report
[authored outcomes](../config-schemas/evaluation.md#episode-results). Changing what drives
the completion clock and curiosity annealing belongs to `EXPERIMENTS.md` and `BAC.md`.

### 1.4 Agents, affordances and items as variable groups

John's working definition: **an agent is an instanced variable group, a bound brain and an action
set.** Affordances and items are variable groups without a brain. UAC already has the variable
groups:

- `agent`-scope variables are one row per agent;
- `affordance`-scope variables are one row per affordance in each world;
- item-scope variables are declared under named `item_profiles`, one row per live item.

What is not built is the rest of the agent: declaring several agents in one world, binding
brains to them, and scoping a brain to all, half, one or a random set of agents. Under the S1
ruling ("Worlds are independent", `CONTRIBUTING.md`) a batch is N independent single-agent worlds, so
"agent" today means "the one agent row of a world". `AGENTS.md` owns that design and the path
from S1 to several agents per world.

---

## 2. The authoring test UAC must pass

John's high-school example is the yardstick: "just declare an agent, health, money, tiredness
and then give them a job and a bed." A student who can write that, train it and see what the
agent learned, without Python, is the user UAC is built for. `REFERENCE_EXPERIMENTS.md` writes it
out in today's syntax, beside a Stellaris-like experiment and the `zyjkl` experiment.

How the example maps onto today's surfaces:

| The student says | Today's UAC spelling | Friction today |
| --- | --- | --- |
| "an agent" | Implicit: each world has one agent (S1). `run.identity.worlds` sets how many worlds | The agent cannot be declared, named or counted per world (`AGENTS.md`) |
| "health, money, tiredness" | Three bounded `agent` variables in `variables`; a rule write each if they drain or recover per tick (since #121) | Nine required fields per variable plus a value or expression and, when exposed, a normalization (§4.1) |
| "a job" | An affordance whose `on_start` interaction writes `money`, with its price on `tiredness` as a `requires` conjunct and a leading command (since #121) | A spatial level must also place it in the arena |
| "a bed" | An affordance that writes `tiredness` down | Hours, if used, are an `available_when` conjunct; `time_in_window` takes the period as an argument, against q32 (§8) |
| what they are measuring | `drive` terms | Readable once learned; curiosity settings still speak of survival (§1.3) |
| what "done" means | `terminals` (for example `health <= 0.0` as failure) | None |

The required families make the minimum pack large for a beginner: six pack families
(`experiment`, `stratum`, `environment`, `actions`, `brain`, `variables`) and six per level
(`curriculum`, `affordances`, `drive`, `learner`, `run`, `evaluation`), plus `arena` on a
spatial level (`universe/families.py:394-521`, 00f971ec; `bars` was the seventh until #121).
`configs/test/terminal_goal` is the smallest compiled example: an aspatial pack in fifteen files.

John's budget for this (11 Dec 2026): "zero setup means take 20 minutes to write out a config and
then send it". The sketch in `REFERENCE_EXPERIMENTS.md` §1 takes 16 files and about 159 lines today,
most of them brain, learner, evaluation and run rather than world. Templates (`PRIMITIVES.md` §4)
and starters (`EXPERIMENTS.md` §5.3) are the proposed way down to that budget.

> **Open question for John:** Should the authoring test be a written acceptance criterion
> (a pack a student writes from a one-page guide, checked by `validate` and `check`), and should
> UAC offer a shorter on-ramp for it? Any on-ramp would have to keep "no hidden defaults": the
> settings a beginner does not write must come from a named, visible tier, not from code.

> **John's ruling (12 Dec 2026, CHANGES.md q17):** Both: a pack selects a named, versioned starter in one line, which the compiler expands, records in the artifact and shows in `inspect`; and a command writes the starter's full files into the pack for a student to see and edit. This is the shorter on-ramp. The written acceptance test is the Schoolyard reference experiment compiled in CI (q22).

---

## 3. Pack anatomy and declaration discovery (built)

**Files are transport; declarations are the unit.** The compiler reads every `.yaml`/`.yml`
document in the pack, subfolders included, dot directories (such as `.compiled/`) excluded, and
identifies each document by its top-level wrapper key, not its filename
(`universe/declarations.py:166`). The path decides only scope: anything under `levels/<id>/` is
that level's, everything else is the pack's. Unknown, ambiguous, misplaced or malformed
declarations are refused with their `file:line`; a duplicate names both origins. The full rules
are in `docs/config-schemas/declarations.md`.

**The family registry is the authority.** `universe/families.py` (`FAMILIES`, line 317) owns
every family's wrapper, schema, scope, required flag, merge policy and identity role. Every
family schema must forbid extra fields, or the registry refuses to load
(`universe/families.py:174-176`). Scope kinds:

- **Pack only:** `experiment`, `stratum`, `environment` (the affordance roster), `actions`,
  `variables`, `items`, `effects`, `action_labels`, `presentation`. Declared under a level, these
  are refused (`DECLARATION_SCOPE`).
- **Level, with an optional pack default:** `curriculum` (to become `level`, see below),
  `affordances`, `rules`,
  `terminals`, `drive`, `arena`, `learner`, `evaluation`, `items_appearance`. A level that
  declares the family replaces the pack's declaration whole; nothing merges across scopes.
- **Pack, replaceable per level:** `brain`. The artifact records the pack baseline as well.
- **Level only:** `run`.

Required families are checked after discovery and merge: a required declaration, not a required
file. The conventional layout, as `configs/default_curriculum` uses it:

```
configs/<pack>/
├── experiment.yaml     # experiment:  pack identity and metadata
├── stratum.yaml        # stratum:     substrate family, rank, metric, movement
├── environment.yaml    # environment: the affordance roster
├── variables.yaml      # variables:   every registry variable (meters included) and item profiles
├── actions.yaml        # actions:     the custom action vocabulary
├── brain.yaml          # brain:       encoder, memory and head (BAC)
├── items.yaml          # items:       item catalog (optional)
├── effects.yaml        # effects:     effect catalog (optional)
├── presentation.yaml   # presentation: how the viewer shows variables, its critical cue (optional)
├── arena.yaml, affordances.yaml, rules.yaml, terminals.yaml, drive.yaml, learner.yaml, evaluation.yaml
│                       # pack defaults for level families
└── levels/<level>/
    ├── curriculum.yaml # enabled actions and affordances, vision, clock, step cap
    ├── run.yaml        # seed, world count, episodes, checkpoint interval, recording
    └── ...             # any level family this level replaces (arena, drive, rules, terminals, ...)
```

> **John's ruling (11 Dec 2026), not yet built:** the level-scoped `curriculum` family is folded
> into the level, so that `curriculum` means only the pack-level plan of Curriculum as Code
> (CAC.md). Its fields (step cap, enabled actions and affordances, vision, temporal mechanics,
> day length) move unchanged into **one `level.yaml` per level**, a level-scoped `level` family
> (John, 11 Dec 2026; CAC.md §1.1; q46). Every existing pack migrates in one step, with no
> backward compatibility. *Not built yet:* main 00f971ec has 80 `curriculum.yaml` files in
> `configs/` and no `level.yaml`.

`learner` is a family of its own (`learner:`), not part of `brain`. Schema pages:
`docs/config-schemas/` has one page per family that has a reference (affordances, brain,
declarations, drive, effects, enabled_actions, evaluation, expressions, items, learner,
presentation, rules, run, terminals, variables; `bars.md` went with the family in #121).
`effects.md`, `enabled_actions.md` and `items.md` open with staleness banners (`affordances.md`
now describes the DTO, 00f971ec); for those, the DTOs in
`src/townlet/config/` and the packs `configs/test/effects_smoke` and `configs/test/items_smoke`
are the working reference (README).

---

## 4. The world-rules surfaces (built)

### 4.1 Variables

One required pack-scope `variables` declaration lists every registry variable. Each must
declare `id`, `scope`, `type`, `lifetime` (`tick`, `episode` or `persistent`), `semantic_type`,
the access policy (`readable_by`, `writable_by`, `exposed_to`) and `bounds` (`[low, high]` or
`null`), and in practice an `initial_value` or a defining `expression` and, when exposed, a
`normalization` (`config/variables_config.py:59-81`). `writable_by` admits only `engine`: an
agent changes state through actions, never by writing a variable directly. A variable reaches the
observation only if it declares `exposed_to: [agent]`. Contract: `docs/config-schemas/variables.md`;
semantics: `VFS.md`.

Access control has two actors only, `engine` and `agent` (`vfs/registry.py:1080-1083`). Engine
dynamics (movement and affordance costs, meter rates, effect admission) write the store directly
rather than through the checked write path, so a variable's `writable_by` does not bind them
*(inferred from reading `environment/affordance_engine.py:173-176`; not run)*. See `VFS.md`.
*Landed since (#121, 00f971ec):* meter rates are authored rules and affordance prices are
authored commands, and every authored write (action, transition rule, command pipeline) to a
variable whose `writable_by` lacks `engine` is refused at compile, `UAC_STATIC_WRITE`
(`universe/validation/static_access.py:120-126`). This is q24, built.

### 4.2 Meters are bounded variables (#119)

A meter is an ordinary `agent`-scope stored `scalar` with declared `bounds`, read and written
everywhere by its bare id. *Landed since (#121):* that is now all a meter is. The `bars` family is
deleted and refused (`universe/declarations.py:23-29`, 00f971ec); depletion, recovery and
cascades are authored `rules` writes, and a lethal bound is an authored failure terminal. The rest
of this section describes 07b865072, where `bars` still added what made a variable a meter:
passive, movement and interaction depletion, natural recovery, cascades to other meters, and
which of its declared bounds is lethal. `resolve_meters` (`config/bars_v2_config.py`) joins the two; a `bars` entry
naming no variable, or a variable of the wrong kind, is refused with one diagnostic per problem.
Every bounded variable the engine may write, meters included, is clamped to its bounds at the
`clamp_and_validate` phase (`vfs/transition_schedule.py:292-294`).

What was left of the meter as a special kind at 07b865072:

- **Its own token.** A meter must be `exposed_to: [agent]` and use a meter normalization
  (`minmax` or `log_scaled` with `clip: true`, `cyclical_sin_cos`, `binary`), because the `meter`
  token publishes it (`config/bars_v2_config.py:189-193`, `meter_problems`). So a meter cannot be
  hidden from the agent today. The pending hash move folds this token into `variable_element`
  (§9). *Landed since (#121):* folded; a meter publishes as `variable_element` only if it is
  exposed, so it may be hidden (q28, built).
- **Costs.** An affordance cost can name only a meter (§8). *Landed since (#121):* affordance
  costs are deleted; a price is a `requires` conjunct and a leading command on any variable (q26,
  built).
- **Cascade thresholds** are capped at 1.0 (`config/bars_v2_config.py:131`) but compared with the
  raw value (`vfs/vtc.py:2908`), so on a meter bounded wider than `[0, 1]` a cascade fires only
  below 1.0. No pack does this yet *(inferred, not run)*. *Landed since (#121):* a cascade is a
  rule with its own authored condition, so the threshold is raw and either direction works.

> **Open question for John:** Should cascade and modulation thresholds be fractions of the
> declared bounds (as `fraction(x)` reads them) or raw values, and should costs name any bounded
> variable? Both are the last bar-era assumptions in the meter path.

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q26):** Thresholds are raw values, and costs may name any bounded variable.

### 4.3 Expressions

Every expression in a pack (variable definitions, `when` and `available_when`, `requires`, rule
conditions and writes, terminals, drive terms, item spawn predicates, effect and interaction
commands) is one closed, typed language, checked at compile in the read context of the site
that uses it (`vfs/namespace.py:209-338` defines the contexts; `world/expression/checked.py:135`
checks). An unknown name, an old spelling (`bar.x`, `vfs.x`), a type or shape mismatch, or a read
the context does not allow is refused at its authored `file:line`.

At run time, evaluation is eager and per world. An invalid operation (log of a non-positive
number, an out-of-range index, an overflow, a non-finite float) marks only its own world's lane;
the site raises `ExpressionDomainError`, naming the site and the worlds, only if a marked value
is selected and used in a live world (`world/expression/domain.py:9`). In a drive term the same
fault is `NonFiniteRewardError` naming the term (`environment/reward_ledger.py:9`). `where`,
`if`, `and` and `or` can guard a lane away. Reference: `docs/config-schemas/expressions.md`
("World axis").

Not in the language yet: filtered reductions across agents (`*_over` with `where:` and
`empty:`, q27) and inventory predicates (`has_item`, `count_items`). *Not built yet:* main
00f971ec has unfiltered `sum_agents`, `min_agents`, `max_agents`, `mean_agents`, `any_agents` and
`all_agents` in global expressions (`world/expression/functions.py:2092-2150`, landed 13 Dec in
#123 against q27); they are to be replaced by filtered `*_over` reductions. *Landed since
(#121):* `time_in_window` works on any day length, but takes the period as a fourth argument,
`time_in_window(time, start, end, period)` (`world/expression/functions.py:2408-2420`), against
q32, which reads the period from `day_length`; the ruling stands. `simplex_noise` is an alias of
`perlin_noise`.

### 4.4 Actions and legality

The action space is composed: substrate movement, then `INTERACT`, then the pack's custom actions
in authored order, then item actions when the pack has items. Every custom action declares a
boolean `when` and its `writes`; every affordance declares `available_when` (masks `INTERACT`)
and `requires` (checked when the interaction resolves). Illegal actions are masked and their
writes never run. The compiler refuses a level on which no enabled action can ever be legal
(`NO_LEGAL_ACTION`, `universe/compilers/legality.py:164-173`); `check` reports states with no
legal action that only sampling can find (§10). Reference: README "World content";
`docs/config-schemas/enabled_actions.md` (banner).

### 4.5 Rules and named phases

`rules` is the general declarative dynamic: a rule has an `id`, a `phase`, an optional
`condition`, and one or more writes to `global`, `agent` or `affordance` variables, meters
included. What a rule reads is derived from its expressions; there is nothing to annotate. The
family is optional, level scope with a pack default, and a resume gate (`rules_hash`, computed
over the lowered rule program, `universe/families.py:243-246`).

The phase graph is closed: `before_movement`, `after_movement`,
`resolve_affordance_access_and_occupancy`, `after_access`, `advance_interaction_progress`,
`after_interactions`, `after_completions`, `tick`, `after_tick`, `after_effects`,
`clamp_and_validate` (`vfs/transition_graph.py:25-37`). Action writes are admitted only up to
`after_completions`; a write to a bounded variable must run at `clamp_and_validate` or earlier;
an unknown phase is refused. Within a phase, writes read the phase-entry snapshot; a later phase
reads what an earlier one wrote. `acted("A")`, `interacted("A")` and `completed("A")` let a rule
react to this step's actions and interactions. Lowering:
`vfs/transition_schedule.py:244-306`. Reference: `docs/config-schemas/rules.md`;
`docs/config-schemas/variables.md` ("Transition phases and evaluation order").

~~No pack under `configs/` declares `rules:`; rules are exercised only by test fixtures.~~
*Landed since (#121):* the demonstration pack's meters move by rules
(`configs/default_curriculum/rules.yaml`), and 69 `rules:` declarations sit under `configs/` at
00f971ec.

### 4.6 Affordances

An affordance is named in the pack's `environment` roster and configured per level in
`affordances`: an `interaction_type` (`instant` or multi-tick with `duration_ticks`),
`available_when`, `requires`, and interaction pipelines (`on_start`, `per_tick`,
`on_completion`) written in the effects command language. *Landed since (#121):* `costs`,
`costs_per_tick` and `opening_hours` are deleted and refused with the spelling to use: a price is
a `requires` conjunct (`m >= c`) and a leading `on_start` or `per_tick` command, and hours are an
`available_when` conjunct (`config/affordances_v2_config.py:35-39`, 00f971ec). A modulation
scales an interaction's benefit, never its cost. A spatial
level places each enabled affordance in its arena (`STRATA.md`). Affordance-scope variables give
each affordance its own state row per world, which is how a depletable stock or a per-affordance
yield is declared (`docs/config-schemas/variables.md`, "Per-affordance initial values").
Reference: `config/affordances_v2_config.py`; `docs/config-schemas/affordances.md` (at
00f971ec it describes the DTO; it carried a staleness banner at 07b865072).

### 4.7 Terminals: the only ending fact

An episode ends only when a terminal fires. A `terminals` declaration lists conditions, each an
`id`, a boolean `when` and an `outcome` of `success` or `failure`. Lethal flags in `bars` lower to
failure terminals named `<meter>_lethal_min`/`<meter>_lethal_max`, checked before the authored
list (`universe/compilers/terminals.py:123-139`). *Landed since (#121):* `bars` is deleted, so
every terminal is authored; the demonstration pack writes its lethal bounds as
`energy_lethal_min` and `health_lethal_min` (`configs/default_curriculum/terminals.yaml`). Terminals run after every transition phase and
expression evaluation, before rewards and observations (`environment/vectorized_env.py:1532-1536`).
When several hold, all are reported and the first is recorded and paid. The curriculum's step cap
is a truncation, not a terminal: the learner bootstraps through it. Every authored terminal must
be paid by at least one `kind: terminal` drive term (`value: '0.0'` to pay nothing). Reference:
`docs/config-schemas/terminals.md`.

Only test packs declare terminals (`configs/test/terminal_goal`, `check_wait`, `drive_recipes`,
`meters_fixtures`). The demonstration levels end at a lethal meter bound or the step cap.
*Landed since (#121):* the demonstration levels end on their authored terminals or the step cap.

### 4.8 Drive (DAC) is a UAC surface

A level's reward is its `drive`: ordered `extrinsic` and `shaping` term lists and one intrinsic
(curiosity) term. A term is a `when` gate and a `value` expression with a `kind`: `step` pays on
every live transition no terminal ended; `terminal` pays on the transition its named terminal
wins; `potential` (shaping only) pays `γ·Φ(s′) − Φ(s)`, with `Φ(s′) = 0` on any ending, and γ
bound from the level's `learner.algorithm.gamma`. The intrinsic term is the curiosity provider's
novelty times `base_weight` times an authored `weight` expression. The compiler checks each term
at its line and lowers the drive to the level's `reward_program`
(`universe/compilers/rewards.py:549`); the runtime evaluates it once per step. Delivered reward
is `extrinsic + intrinsic + shaping`, each logged. Reference: `docs/config-schemas/drive.md`;
old reward strategies map to recipes in `docs/concepts-index.md`.

A drive is a per-agent reward. A group measure ("average health of every living agent in the
box") needs reductions across agents and an authored filter for "living" (`EXPERIMENTS.md`).
Filtered reductions (`*_over`, q27) are not built; main 00f971ec has only the unfiltered
`mean_agents` and family, landed against q27 and to be replaced.

---

## 5. Effects

### 5.1 What is built

An effect is a timed behaviour attached to a scope entity. The pack-scope `effects` catalog
declares each effect's `id`, `scope` (`global`, `agent`, `item` or `affordance`), `duration`,
`reapply_policy` (`stack`, `renew`, `merge`, `replace`), `observable`, and four command pipelines:
`on_spawn`, `on_tick`, `on_despawn` (natural expiry) and `on_interrupt` (a `replace` or `merge`
reapplication). A required `max_active_effects` gives the per-scope budget of concurrent
instances one scope entity may carry; it is required when any effect is declared and refused
when none is (`config/effects_config.py:302-362`). *Landed since (#125):* it is capped at 64 per
scope, `CONFIG_LIMIT_EXCEEDED` (`universe/validation/limits.py:27, 74-79`, 00f971ec).

The command language (one kind per node, every field of that kind authored) is shared with
affordance interactions and item hooks: `modify`/`value`, `spawn_effect`, `spawn_item`,
`if`/`then`/`else`, `switch`/`cases`/`default`, `for_each`/`do`, `parallel`, `delay`/`do` and
`sample` (`config/effects_config.py:95-160`). Commands are checked as expressions at compile
(§4.3), lowered to compiled programs (`effects/compiler.py`, `universe/compilers/effects.py`),
and run by the effect manager, scheduler and executor (`effects/manager.py`,
`effects/scheduler.py`, `effects/executor.py`). Effects tick after passive depletion and
cascades, before `after_effects` and `clamp_and_validate` (`environment/vectorized_env.py:1500-1518`).
*Landed since (#121):* depletion and cascades are authored rules, so effects tick after the
`tick` and `after_tick` rule phases, and the effects tick commits its writes once when it
finishes (`environment/vectorized_env.py:1478-1527`, 00f971ec).
A spawn beyond the budget is not admitted, in that world only, and is recorded in
`EffectManager.spawn_refusals` (`effects/manager.py:218-224`). Observable effects publish
`effect` tokens. The runtime (scheduling, admission, per-world RNG custody) is described in
`RUNTIME.md`.

### 5.2 Parses but inert

- ~~**`for_each … as:`** is accepted and never bound.~~ The parser copies the name onto the command
  node (`effects/parser.py:89`), and nothing reads it (`config/effects_config.py:141`: "not yet
  bound; WP7"). `configs/trial_k_cold` authors it, and CI validates that pack. *Landed since
  (#125):* `as:` is deleted, and `for_each: active_effects`, which ran its body on the agent's own
  row once per active effect, is refused at compile (`effects/collections.py:31-33`, 00f971ec).
- **`for_each: all_agents`** always yields one row, the pipeline's own world's agent
  (`effects/collections.py:13-15`). This is correct under S1, and it is the only way a `global`
  or `affordance` effect addresses agents (`effects/manager.py:474-479`).
- **A zero budget** for a scope silently refuses every spawn at run time; it is not refused at
  compile (still true at 00f971ec; q25 refuses it). **There is no ceiling** on
  `max_active_effects` (`Field(ge=0)`, `config/effects_config.py:320`); effect token capacity grows
  with it (the remediation record, since deleted, measured a budget of 1e6 taking 21 s and 3.9 GB
  to compile). *Landed since (#125):* capped at 64 per scope (§5.1).
- **An effect cannot name affordance state** (`docs/config-schemas/variables.md`, affordance
  scope).

### 5.3 Meter writes and bounds (rechecked after #119)

The remediation record (since deleted) noted that bar writes made by `effects.tick` were not
clamped at commit. After #119 they are clamped at `clamp_and_validate`: effects tick before that phase
(`environment/vectorized_env.py:1500-1518`), and every bounded variable whose `writable_by`
includes `engine` gets a bounds clamp there (`vfs/transition_schedule.py:292-294`,
`vfs/vtc.py:2983-3007`). Two gaps remain *(inferred from reading, not run)*:

- an effect's write is not clamped at its own commit, so another command in the same tick or a
  rule at `after_effects` can read it out of bounds until `clamp_and_validate`;
- a bounded variable declared `writable_by: []` gets no bounds clamp, yet effects and engine
  dynamics write the store directly (§4.1).

*Landed since (#121, 00f971ec):* the effects tick ends in one commit, `commit_worlds`, that holds
every bounded variable of the worlds that ran to its declared bounds
(`environment/vectorized_env.py:1526-1527`; `vfs/registry.py:414-426`), so an `after_effects`
rule reads bounded values; and an authored write to a variable whose `writable_by` lacks `engine`
is refused at compile (§4.1). Whether any engine write still bypasses both was not rechecked.

### 5.4 Exercise

No level of `configs/default_curriculum` uses an effect; its catalog is empty. Effects appear in
`configs/test/effects_smoke` and `items_smoke`, `configs/reference/model_pack`,
`configs/trial_k_cold` and `configs/trial002_money_log_gdp`. No pack declares an
`affordance`-scope effect.

> **Open question for John:** For `for_each … as:`, the zero budget and the missing ceiling:
> build out, refuse at compile, or cut? vision.md says "an accepted option that nothing consumes
> is deleted, not kept for later."

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q25):** Surface that parses but never runs is refused at compile or cut.

---

## 6. Items

### 6.1 What is built

The pack-scope `items` catalog declares item types: `id`, `name`, `icon`, `tags`, `exclusive`,
`vfs_profile` (the item-profile whose variables are its state), optional `duration` and
`cooldown`, and interaction hooks (`on_pickup`, `on_use`, `on_drop`, plus named
`local_commands` and `inventory_commands` that become custom verbs), together with
`max_items_per_agent` and `max_items_in_world` (`config/items_config.py:124-226`). A level's
`items_appearance` declares one rule per item type: `spawn_count`, placement (`random`, `fixed`,
`grid` or `scripted`), an optional schedule (`periodic`, `time_window`, `poisson`, `normal`),
`max_total` and a `when` predicate (`config/items_config.py:259-445`; spawn modes fixed in #118).
The engine adds pick-up, use and drop actions when the pack has items; carried items appear in
the observation as `item` tokens. Runtime: `items/manager.py`, `items/inventory.py`,
`items/action_handlers.py`; see `RUNTIME.md`.

### 6.2 Parses but inert, and missing

- **`tags`** is required and never read: it is copied onto the compiled item type and the live
  instance (`universe/compilers/effects.py:215`, `items/manager.py:447`) and nothing consumes it.
- **Expressions cannot read an inventory:** there is no `has_item` or `count_items`. To end an
  episode on an item fact, an item hook must write an agent variable that a terminal reads
  (`docs/config-schemas/terminals.md`).
- Item tokens carry no item-type identity *(inferred, from the read-up)*.
- **The item join (q53a).** v3 says an item's `variable_element` rows carry the same `owner_slot`
  as its `item` token. At 00f971ec they don't: the token's `owner_slot` is the holder's inventory
  slot, -1 on the ground (`environment/token_publishers.py:322`), and the rows' `owner_slot` is the
  item's own slot (`universe/dto/token_spec.py:1185-1190`). Ruled 13 Dec 2026 (option a): the item
  token gets its own slot field beside the holder's slot. *Not built yet.*
- The remediation record (since deleted) listed carried-item limits (a carried exclusive item has
  no token or state row; a shared carried item reports its ground position). Not rechecked on
  this pass.

### 6.3 Exercise

`configs/default_curriculum` declares an empty catalog with zero capacity. Items are exercised by
`configs/test/items_smoke`, `configs/test/token_transfer_b`, `configs/reference/model_pack` and
`configs/trial_k_cold` (the packs that declare `items_appearance`).

> **Open question for John:** Should item `tags` gain a reader (an expression or filter over
> tags), or be cut?

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q25):** Surface that parses but never runs is refused at compile or cut.

### 6.4 Items stay; the inventory moves out (John's ruling, target)

John ruled on 11 Dec 2026: items are entities and belong in core, but "the concept of an object
having 'a collection of items' is not the same". "Object and object array = primitive"; treating
an object array as an inventory, drop and pick-up commands, weight and splitting stacks are
"value add". Today the inventory is in core: `items/inventory.py` (`InventoryState`), the GET,
USE_SLOT_N and DROP_SLOT_N handlers in `items/action_handlers.py`, `max_items_per_agent` and
carried items in the item token. Under the ruling these become a template (`std/inventory`) built
from an object array on the agent group, custom actions and a capacity rule. `PRIMITIVES.md` §3
holds the mapping and the open questions (object array as a group member or a group of its own).

---

## 7. Variable groups with and without a brain (target, not built)

The target model, owned by `AGENTS.md`, reads UAC's scopes as instanced variable groups:

- an **agent** is an instanced variable group with a bound brain and an action set;
- an **affordance** or an **item** is an instanced variable group without a brain, acted on
  through the agent's actions and through rules and effects.

For UAC this means, as design direction rather than built fact:

- several instances of an agent group per world, each with its own rows, and a per-world count
  that is declared, not implied;
- reductions across instances (`*_over`, such as `mean_over(villager, health, where: alive)`,
  filtered by an authored predicate such as "living", which is itself a declared variable or
  expression, not an engine concept; q27). *Not built yet:* main 00f971ec has the unfiltered
  `sum_agents` and family, landed against q27 and to be replaced;
- `global` meaning one value per world shared by its agents, as it does now;
- scopes relating two agents (the deleted `pair` and `message` scopes) returning only once
  agents per world is declarable (S1, "Worlds are independent" in `CONTRIBUTING.md`).

> **Proposal (not decided):** Brain binding, scoping (all, half, one or a random set of agents)
> and explicit agent/brain pairings are declarations, compiled and hashed like any other family
> (`COMPILER.md` §12), so that two experiments that differ only in their pairing have different,
> comparable identities.

---

## 8. Embodied assumptions still in the code

These are places where the code assumes a creature in a place with a day, not a variable group.
Each is a gap against "build any DRL experiment out of primitives". Rows struck through were
removed by #121 (12 Dec); the note in each says what replaced it.

| Assumption | Where | Effect |
| --- | --- | --- |
| One agent per world | S1 ruling; `vfs/schema.py:48-54` | No several-agent worlds, no competing brains in one world |
| Position is substrate state, not a registry variable | `environment/vectorized_env.py:578` (`self.positions`) | No authored position write (README "Intended") |
| ~~Costs can name only meters~~ | `universe/validation/semantics.py:840-843` (`AFFORDANCE_INVALID_METER`); `environment/affordance_engine.py:175-176, 258-259` | ~~A non-meter bounded variable cannot be a cost~~ *Landed since (#121):* affordance costs are deleted; a price is a `requires` conjunct and a command on any variable (q26) |
| ~~`costs_per_tick` keys are not checked at the semantic stage~~ | only `costs` is checked at `semantics.py:840`; the token-spec builder appears to refuse an unknown meter later (`universe/dto/token_spec.py:1529-1531`) *(inferred, not run)* | *Landed since (#121):* `costs_per_tick` is deleted; a command's target is checked like any write |
| ~~Opening hours assume a 24-tick day~~ | hours are `0..23`/`1..28` (`config/affordances_v2_config.py:40-41`); refused unless the day period is 24 (`universe/validation/semantics.py:472-505`); 24 hour lanes in the token (`universe/dto/token_spec.py:393`) | *Landed since (#121):* `opening_hours` and the hour lanes are deleted; hours are an `available_when` conjunct over a clock variable |
| `time_in_window` assumes 24 ticks | `world/expression/functions.py:1290` | *Landed since (#121):* it takes the period as a fourth argument (`world/expression/functions.py:2408-2420`, 00f971ec), so any day length works. q32 rules the period comes from `day_length`; *not built yet* as ruled |
| Multi-tick interactions need the day clock (triage of the Gemini review, 11 Dec 2026) | `universe/validation/semantics.py:695-719` refuses any `interaction_type: multi_tick` affordance (`MULTI_TICK_REQUIRES_TEMPORAL`) unless `stratum.temporal_support: enabled` and `active_temporal: true`; `environment/action_executor.py:213` falls back to instant resolution otherwise | A bed that takes three ticks needs a 24-tick day switched on, though progress only needs the tick count. Still true at 00f971ec (`universe/validation/semantics.py:611-634`) |
| ~~Cascades fire only below a threshold capped at 1~~ (triage of the Gemini review, 11 Dec 2026) | `config/bars_v2_config.py:131` (`threshold` in `[0, 1]`); lowered as `source < threshold` on the raw value (`vfs/vtc.py:2908`) | "Too tired hurts health" (above a threshold) and any meter with bounds beyond `[0, 1]` cannot be written as a cascade; a rule can. *Landed since (#121):* every cascade is a rule |
| Access actors are only `engine` and `agent` | `vfs/registry.py:1080-1083` | No role-based visibility |
| ~~Hidden defaults on affordances~~ | `costs` and `costs_per_tick` use `default_factory=dict` (`config/affordances_v2_config.py:96-103`); `opening_hours.schedule` uses `default_factory=list` (line 58); the file is blanket-waived in `.defaults-whitelist.txt:134` | Omitting a cost silently means "no cost", against the no-defaults rule. *Landed since (#121):* the fields are gone. The file is still blanket-waived (`.defaults-whitelist.txt:133`, 00f971ec) |
| Other hidden defaults behind blanket waivers | `config/actions_config.py` (`writes`, line 43), `config/effects_config.py`, `config/items_config.py` (whitelist lines 133-141) | Same class of problem; counted by `.defaults-ratchet` (`COMPILER.md` §11). Still true at 00f971ec (`.defaults-whitelist.txt:132, 139, 140`; ratchet 324): item, action and rule defaults remain (q18; not built) |
| Success measured as survival | `curriculum/static.py:20`; `exploration/adaptive_intrinsic.py` | §1.3 |

> **Open question for John:** Should the affordance and item defaults above be removed before
> the hash move, so every authored cost and schedule is explicit, or with it?

> **John's ruling (12 Dec 2026, CHANGES.md q18):** with the hash move, so packs break once. Under his no-backward-compatibility policy (HLD.md §1) this needs no migration care.

---

## 9. The token-schema hash move (built, #121)

*Landed since (#121, 12 Dec 2026):* the move below is built. At 00f971ec `TokenType` is
`self, affordance, agent, item, effect, variable_element, structure`
(`universe/dto/token_spec.py:122`); the meter token, its lethal lanes and the 24 hour lanes are
gone; the affordance token carries only its interaction type, duration and position
(`universe/dto/token_spec.py:337-352`); `token_type_schema_hash` moved from `de093a6e9f59924e` to
`1bfd0b775e0034eb`, equal on every compilable level. Token identity v3 landed in the same lane
(the ruling box below). Two parts went or stay against a ruling:

- *Not built yet as ruled (q30):* one `structure` token per blocked region, with a cap. Main
  publishes one slot per blocked cell with no cap (`environment/token_publishers.py:528-545`); the
  ruling stands and the code is to be undone.
- *Not built yet (q53a):* the join key. The item token needs its own slot field beside the
  holder's slot (§6.2).

The text below is the plan as it stood at 07b865072.

The remediation STATUS (§2, updated 2026-12-08; the file was deleted in #125) planned one change
to the token type schema, moving `token_type_schema_hash` once:

- the `meter` token folds into `variable_element`;
- the meter token's lethal lanes are deleted;
- a `structure` (wall) token is added;
- opening hours fold into `available_when`, deleting the 24 hour lanes;
- the affordance token's command summary is cut.

None of it has landed. On main 07b865072 `TokenType` is still `self, meter, affordance, agent,
item, effect, variable_element` (`universe/dto/token_spec.py:136`), `MeterTokenPublisher` is live
(`environment/token_publishers.py:486`) and the `open_hour_*` lanes exist
(`universe/dto/token_spec.py:393`). The #120 landing states "Hashes: none move."

When it lands, §4.2's "a meter must be exposed to the agent" and §8's opening-hours rows should
be revisited. (Done in this update: both are marked as removed by #121.)

> **John's rulings (12 Dec 2026, from his local Hamlet session):** in the same lane, learned slot
> identity is keyed by the entity it binds and designer-declared traits are added, declared as
> one root mapping per family (`traits: {role: [entity, ...]}`). Twins are refused or stamped
> per brain (VFS.md §5.1).
>
> *Landed since (#121, 00f971ec):* the twin rule is decided per level at compile
> (`universe/compilers/observation.py:240-292`): a feedforward `token_set` brain with
> `slot_identity: none` refuses twins, a recurrent one compiles them stamped `history_only`, and a
> linear row encoder under mean pooling is stamped `sums_only`. The stamps are in every run record
> a comparison reads. `slot_identity: learned` is keyed by declaration, effects have their own
> table, and `traits` sits at the root of `variables`, `effects` and `affordances`
> (`config/trait_roles.py`; `universe/families.py:446-476`).

> **Open question for John:** Once meters publish as `variable_element`, may a meter be hidden
> from the agent (no `exposed_to: [agent]`)? Today the meter token forces exposure.

> **John's ruling (12 Dec 2026, CHANGES.md q28):** The meter vocabulary becomes neutral (per-tick rate, per-action rates keyed by action, authored terminals for lethal, cascades with a comparison), with the token hash move; and a meter may be hidden from the agent, since existence and exposure are separate.

---

## 10. Checking a pack (`check`)

`python -m townlet.universe check <pack> --level L --ticks N --seed S` compiles the pack, steps
one seeded CPU world with random legal actions, and at every sampled state branches every legal
action from the same world state, comparing the successors bitwise (world state, physical reward,
termination and truncation; no learner runs). It reports
(`universe/__main__.py:331-361`, `universe/behavior_check.py`):

- groups of actions that were indistinguishable wherever they were legal together (exit 1);
- states with no legal action (exit 1);
- actions never seen legal, and authored terminals never seen firing (advisories; not proof of
  unreachability).

`check` is a local authoring probe, not part of CI. It answers "does my world do what I think?"
for the authoring test in §2. The split between what `compile` refuses and what `check` reports
is in `COMPILER.md` §7.

---

## 11. What compilation buys

A pack compiles to a `CompiledUniverse` that carries a content hash for every declaration family
that has an identity role, plus derived hashes over the VFS products (variable schema,
observation, action schema, transition graph, expressions, combined as `vfs_hash`) and the token
contract (`token_type_schema_hash`, `layout_hash`). Do not count them from a document: the
registry generates the declaration hash fields (`universe/families.py:509-514`,
`artifact_hash_fields`) and decides which gate resume (`universe/families.py:607-627`,
`checkpoint_fields` and `resume_gate_hash`). `COMPILER.md` §9 and `HLD.md` describe the gate.

What that buys:

- **Reproducibility.** A checkpoint is refused on any identity mismatch: changing an arena's
  boundary from `clamp` to `wrap` stops a resume (README "Reproducibility").
- **Comparison.** Two experiments of a similar design differ in exactly the families whose
  hashes differ. `EXPERIMENTS.md` builds the comparison story on this.
- **Transfer.** The token type schema is the transfer contract; every compilable shipped level
  has the same `token_type_schema_hash` while observation width differs per level (README).
- **Deployment (target, not built).** A trained policy should drop into any host that publishes
  the same declared variables and accepts the same action vocabulary. No export path exists.

Never quote observation widths or token counts in a document; ask the artifact
(`level.token_spec.total_dims`, `level.token_spec.census`).

### 11.1 Declared observation gates (target, not built)

A proposal recorded on 2026-08-24, not designed: make observability itself a declaration, a
per-(observer, source) predicate that masks what reaches an agent. Today's fixed `vision_range`
would become one case of it. It is the dynamic counterpart of `exposed_to`/`readable_by`, and
tokens with per-token presence are its natural carrier. README lists it as "Intended".

---

## 12. Open questions for John (collected)

1. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): drive and terminals are define tier; measures are user settings. With q15 and q55, the drive's term list is define and its weights are user-tier fields that a CAC step may drift.** (CHANGES.md q16) Was: Are drive and terminals part of the define tier or of the experiment on top of it (§1.1)?
2. **Decided 12 Dec 2026 (John accepted the lean): the on-ramp is starters (q17); the written acceptance test is the Schoolyard reference experiment compiled in CI (q22).** (CHANGES.md q17) Was: Should the high-school example be a written acceptance test, and should there be a shorter,
   still explicit, on-ramp (§2)?
3. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): thresholds are raw values, and costs may name any bounded variable.** (CHANGES.md q26) Was: Thresholds as fractions or raw values; costs on any bounded variable (§4.2)? *Built in #121.*
4. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): surface that parses but never runs is refused at compile or cut.** (CHANGES.md q25) Was: `for_each … as:`, zero effect budget, unbounded budget: build, refuse or cut (§5)? *Partly built in #125:* `as:` deleted and the budget capped at 64; a zero budget still compiles.
5. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): surface that parses but never runs is refused at compile or cut.** (CHANGES.md q25) Was: Item `tags`: give it a reader or cut it (§6)? *Not built yet:* `tags` still parses and is never read.
6. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): the compiler, not a source lint, enforces no hidden defaults; the affordance and item hidden defaults go with the hash move, so packs break once (no backward compatibility, HLD.md §1).** (CHANGES.md q18) Was: Remove the affordance/item hidden defaults before or with the hash move (§8)? *Partly built:* the affordance defaults went with #121; item, action and rule defaults remain, and the check is still a source lint.
7. **Decided 12 Dec 2026 (John accepted the lean): the meter vocabulary becomes neutral (per-tick rate, per-action rates keyed by action, authored terminals for lethal, cascades with a comparison), with the token hash move; and a meter may be hidden from the agent, since existence and exposure are separate.** (CHANGES.md q28) Was: May a meter be hidden from the agent once the meter token is folded (§9)? *Built in #121.*

---

## 13. Reference index

- Schemas: `docs/config-schemas/` (see §3 for the list and the three bannered pages).
- Old mechanic names and where they went: `docs/concepts-index.md`.
- Compiler and CLI (`validate`, `compile`, `inspect`, `check`): `COMPILER.md`.
- VFS (the ABI): `VFS.md`. Strata: `STRATA.md`. Brain and learner: `BAC.md`.
- Agents, brain binding and scoping: `AGENTS.md`. Measures, done, comparison, settings tiers:
  `EXPERIMENTS.md`. Environment, effects and items runtime, custody: `RUNTIME.md`. Worked
  experiments: `REFERENCE_EXPERIMENTS.md`.
- Status: `README.md`, authoritative over this document where they disagree.
