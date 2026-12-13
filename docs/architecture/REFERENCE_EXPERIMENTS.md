# Reference experiments

Document date: 2026-12-11, updated 2026-12-13 for main 00f971ec.
Status: Decided design. Rulings are John's, 11-13 Dec 2026, numbered as in
[OPEN_QUESTIONS](OPEN_QUESTIONS.md) (decisions log: [CHANGES](CHANGES.md)).

File:line evidence cites main 07b865072 (11 Dec) unless it names 00f971ec. *Landed since*
notes mark what PRs #121-#125 changed on 12-13 Dec; where a note and older text disagree,
the note is current.

> **Decided (q22, 12 Dec 2026):** three small reference experiments are the yardstick for
> auditing Hamlet against its strategic intent: "give game designers and high school students
> a way to play around with DRL without having to learn Python". They become **packs compiled in
> CI**, and the yardstick gains an A-against-B pair (the same world with two reward designs,
> compared on one declared measure). *Not built yet: at 00f971ec the only reference pack is
> `configs/reference/model_pack`; CI already validates every pack under `configs/`
> (`scripts/validate_compiler_cli.py:12`, run by `.github/workflows/tests.yml:30-33`), so the new
> packs get CI once they exist.* The sketches below are **not yet compiled packs**: they are an
> audit of the code at 07b865072, written in its grammar. The pack contents themselves, and the
> verdicts, are the audit, not ruled design.

> **Grammar removed on 12 Dec (#121), applying to every sketch below.** The sketches were written
> against the grammar of 07b865072 and keep it, so they no longer parse at 00f971ec. What changed:
>
> - **`bars` is deleted.** A meter is a bounded agent variable read and written by its bare id.
>   `depletion` and `recovery` rates become authored transition rules (a `phase: tick` rule for a
>   per-tick rate; `phase: after_movement` with `acted_movement()`, or a rule conditioned on
>   `acted("INTERACT")`, for per-action rates); `cascades` become rules with any comparison and a
>   raw threshold (q26); `lethal_min`/`lethal_max` become authored failure terminals. The
>   `bars:` wrapper is refused with that advice (`universe/declarations.py:23-28` at 00f971ec).
>   See `configs/simple/levels/L0_simple/rules.yaml` and `terminals.yaml`.
> - **Affordance `costs`, `costs_per_tick` and `opening_hours` are deleted** and refused with the
>   replacement (`config/affordances_v2_config.py:36-40` at 00f971ec): a price is a `requires`
>   conjunct (`m >= c`) plus a leading command (`modify: m, value: m - c`) in `on_start` or
>   `per_tick`, on any bounded variable; opening hours are an `available_when` conjunct
>   `time_in_window(<clock>, start, end, <period>)`. See `configs/default_curriculum/affordances.yaml`.
> - **Affordance `modulations` is deleted** (`config/affordances_v2_config.py:172-180` at
>   00f971ec): a scaling is a `let` in the affordance's command list, read by the commands it
>   scales, and it scales a benefit, never a cost.
> - **`traits` is a required map** at the root of `variables`, `effects` and `affordances`
>   (`traits: {}` when a pack names none; `config/affordances_v2_config.py:171`,
>   `config/variables_config.py:318`, `config/effects_config.py:320` at 00f971ec).
> - **`for_each ... as:` is deleted** (#125).
>
> Each affected sketch carries a short note naming which of these it uses. The verdict rows that
> rest on the removed grammar carry *Landed since* notes; they are not rewritten.

**The time budget.** John's target for a pro/am researcher (11 Dec 2026): "zero setup means take
20 minutes to write out a config and then send it". Each reference experiment should be writable
in that time. The counts below (Schoolyard: 16 files, 159 lines, about 200 values) are the
measure of the distance to that budget; templates (`PRIMITIVES.md`) and starters
(`EXPERIMENTS.md` §5.3) are the proposed way across it.

## Why three experiments

The five pillars (VFS, BAC, UAC, Strata, the compiler) are meant to be a kit: "a system that
lets you build any DRL experiment you can think of out of primitives and compare it against
another one of a similar design". An abstract audit of a kit tends to grade each part on its
own terms. A reference experiment grades the parts together, from the author's seat. Three
are chosen so that each one leans on a different promise:

| Experiment | The promise it tests | Expected result |
| --- | --- | --- |
| **Schoolyard** | A student can write a world in plain words and get it trained, with no Python. | Expressible, with a lot of friction. |
| **Zyjkl** | The engine has no built-in idea of survival: an experiment is only "what are you measuring and what are you calling done". | Expressible; survival leaks into telemetry and curiosity. |
| **Stellaris-like** | Several agents, competing brains and group-level measures, the case that motivated the kit. | Blocked. |

Each section gives the goal in one sentence, a pack sketch in today's syntax, what is
measured, what counts as done, and a verdict table.

### How to read the verdicts

- **Expressible today**: the config DTOs, validators and compilers read as accepting it, and
  where a shipped or test pack already does the same thing, that pack is named.
- **Friction**: expressible, but the author must write something they would not understand,
  or bend their idea to fit the vocabulary.
- **Blocked**: refused at parse or compile, or there is no place to say it. A YAML line that
  would refuse today carries a trailing `# BLOCKED: <reason, file:line>`.

Nothing here was run. The compiler and test suite were not executed for this pass, so
"expressible" is a reading of the code at `main` 07b865072, not a compile. Paths are relative to
`src/townlet/` unless they start with `configs/`, `docs/` or a dot. README is the status authority
for what ships.

### Status at a glance

| Capability the three need | Status | Evidence |
| --- | --- | --- |
| Bounded agent variables (health, money, tiredness, zyjkl) | Built | `config/variables_config.py:54-81`; meters are bounded variables (#119) |
| Affordances that write any variable | Built | `config/affordances_v2_config.py:107-115`; `configs/simple` |
| Custom actions that write a variable | Built | `config/actions_config.py:42-45`; `configs/test/terminal_goal/actions.yaml` |
| Authored success and failure terminals | Built | `config/terminals_config.py`; `configs/test/terminal_goal` |
| Rewards as drive terms, paid on terminals | Built | `config/drive_config.py:35-79` |
| Per-tick rules (`rules` family) | Built, in no shipped pack. *Landed since (#121, 00f971ec):* every survival pack authors its depletion, costs and cascades as rules | `config/rules_config.py`; 00f971ec: `configs/default_curriculum/rules.yaml`, `configs/simple/levels/L0_simple/rules.yaml` |
| A declared measure separate from reward | Target (not built; user tier, q16) | no family in `universe/families.py:317-452` |
| Success-based curriculum clock and curiosity annealing | Target (not built; ruled in q19): both read survival time | `curriculum/static.py:20`, `curriculum/completion.py:177`, `exploration/adaptive_intrinsic.py:211-244` |
| Several agents per world | Target (not built): S1 ruling | `docs/remediation/STATUS.md` §3 (deleted in #125; the rule is `CONTRIBUTING.md:120-123` at 00f971ec); `vfs/schema.py:51-53` |
| Reductions across agents (filtered `*_over`, q27) | Target (not built). *Not built yet: main 00f971ec has `sum_agents` and family (landed 13 Dec against q27), unfiltered; they are to be replaced by filtered `*_over` reductions* | 00f971ec: `world/expression/functions.py:1602-1638, 2092-2151` |
| Brain scoping and agent/brain pairings | Target (not built) | `universe/families.py:340-349`; `population/vectorized.py:404` |
| Comparing two experiments | Target (not built; minimal run-against-run ruled in q20) | `demo/policy_evaluation.py:15-16` ("makes no learning-quality claim; that needs a declared cohort") |
| A starter tier for brain, learner, evaluation and run | Target (not built) | every field of all four is required with no default |

---

## 1. Schoolyard

**Goal:** "Just declare an agent, health, money, tiredness and then give them a job and a bed",
and train it.

**What is measured:** whether the agent saves up before it collapses: the share of episodes
that end in the success terminal, and how many ticks that takes.

**What counts as done:** the author chooses. This sketch declares one success
(`money >= 100`, "saved up") and one failure (`health <= 0`, "collapsed"). Neither is survival
time; an episode that reaches neither is cut at `curriculum.episode.time_limit`, which is a
truncation, not an ending.

### The world in plain words

- Health, money and tiredness, each a bounded number per agent.
- Tiredness creeps up every tick.
- Working at the Job pays 10 money and adds 0.2 tiredness.
- Sleeping in the Bed takes away 0.5 tiredness.
- While tiredness is above 0.8, health drops by 0.02 a tick.
- A 5 by 5 town with the Job and the Bed placed at random.

That is about a dozen facts. The pack below is the smallest one that the code reads as
accepting.

### Pack sketch

> **Not yet a compiled pack (q22); written in the 07b865072 grammar.** Removed on 12 Dec (#121)
> and used below: `bars.yaml` (the three meters' rates and lethal flags; at 00f971ec "tiredness
> creeps up" is a `phase: tick` rule with an `additive_delta` of 0.01 on `tiredness`, and no rule or terminal is
> needed for a rate of zero), `opening_hours: {enabled: false}` on both affordances (drop it; hours
> would be an `available_when` conjunct) and `modulations: []` (drop it; a scaling is a `let`).
> The `variables` and `affordances` wrappers also need `traits: {}`. The `curriculum.yaml` family
> is still current at 00f971ec; q46 folds it into `level.yaml` (not started).

All families but `run` sit at pack scope, so the pack has one level and one level file. The
compiler discovers declarations by their wrapper key, not their file name, so all of this could
also be one file split with `---` (`docs/config-schemas/declarations.md`, "Scope and discovery").

```yaml
# experiment.yaml
experiment:
  version: "1.0"
  experiment_name: schoolyard
  metadata:
    name: Schoolyard
    description: An agent with health, money and tiredness, a job and a bed.

# stratum.yaml: the kind of space
stratum:
  substrate:
    type: grid
    grid: {topology: square, distance_metric: manhattan, diagonals: false}
  temporal_support: disabled

# environment.yaml: the affordance name registry (Job and Bed, first of four mentions)
environment:
  version: "1.0"
  affordances:
    - name: Job
    - name: Bed

# actions.yaml: the grid supplies movement and INTERACT; no custom actions
actions:
  version: "1.0"
  custom_actions: []
  labels: {preset: gaming}        # FRICTION: required, cosmetic (identity: False, config/actions_config.py:75)

# variables.yaml: "declare an agent, health, money, tiredness"
variables:
  version: "1.0"
  item_profiles: []
  declarations:
  - id: health
    scope: agent                  # this is the only way to "declare an agent": scope on each variable
    type: scalar
    lifetime: episode
    semantic_type: custom
    readable_by: [engine, agent]
    writable_by: [engine]
    exposed_to: [agent]
    initial_value: 1.0
    bounds: [0.0, 1.0]
    normalization: {kind: minmax, clip: true, min: 0.0, max: 1.0}   # FRICTION: repeats bounds; must equal them for a meter
  - id: money
    scope: agent
    type: scalar
    lifetime: episode
    semantic_type: custom
    readable_by: [engine, agent]
    writable_by: [engine]
    exposed_to: [agent]
    initial_value: 0.0
    bounds: [0.0, 100.0]
    normalization: {kind: minmax, clip: true, min: 0.0, max: 100.0}
  - id: tiredness
    scope: agent
    type: scalar
    lifetime: episode
    semantic_type: custom
    readable_by: [engine, agent]
    writable_by: [engine]
    exposed_to: [agent]
    initial_value: 0.0
    bounds: [0.0, 1.0]
    normalization: {kind: minmax, clip: true, min: 0.0, max: 1.0}

# bars.yaml: every variable here is a meter, so each needs a full rate entry
bars:
  version: "1.0"
  meters:
  - name: health
    depletion: {passive: 0.0, move: 0.0, interact: 0.0}
    recovery: {natural: 0.0}
    bounds: {lethal_min: false, lethal_max: false}
  - name: money
    depletion: {passive: 0.0, move: 0.0, interact: 0.0}
    recovery: {natural: 0.0}
    bounds: {lethal_min: false, lethal_max: false}
  - name: tiredness
    depletion: {passive: 0.0, move: 0.0, interact: 0.0}
    recovery: {natural: 0.01}     # FRICTION: "tiredness creeps up" is spelled as tiredness "recovering"
    bounds: {lethal_min: false, lethal_max: false}
  cascades: []

# affordances.yaml: "give them a job and a bed" (second mention of each name)
affordances:
  version: "1.0"
  affordances:
  - name: Job
    interaction_type: instant
    available_when: "true"
    requires: "true"
    opening_hours: {enabled: false}
    interactions:
      on_start:
      - {modify: money, value: "money + 10.0"}
      - {modify: tiredness, value: "tiredness + 0.2"}
  - name: Bed
    interaction_type: instant
    available_when: "true"
    requires: "true"
    opening_hours: {enabled: false}
    interactions:
      on_start:
      - {modify: tiredness, value: "tiredness - 0.5"}
  modulations: []

# rules.yaml: "while tiredness is above 0.8, health drops"
rules:
  version: "1.0"
  rules:
  - id: exhaustion
    phase: after_effects
    condition: "tiredness > 0.8"
    writes:
    - {variable_id: health, expression: "-0.02", composition: additive_delta,
       condition: null, clamp: null, effect: null}

# terminals.yaml: what counts as done
terminals:
  conditions:
  - {id: saved_up, when: "money >= 100.0", outcome: success}
  - {id: collapsed, when: "health <= 0.0", outcome: failure}

# drive.yaml: what the agent is paid
drive:
  extrinsic:
  - {id: saved_up_pay, kind: terminal, terminal: saved_up, when: "true", value: "1.0"}
  - {id: collapsed_pay, kind: terminal, terminal: collapsed, when: "true", value: "-1.0"}
  shaping: []
  intrinsic: {strategy: none}

# curriculum.yaml (third mention of Job and Bed)
curriculum:
  active_vision: global
  vision_range: null
  active_temporal: false
  day_length: null
  episode: {time_limit: 500}
  enabled_affordances: [Job, Bed]
  enabled_actions: null           # null: every substrate action, and no custom action (universe/compilers/actions.py:136)

# arena.yaml: the 5 by 5 town (fourth mention of Job and Bed)
arena:
  axes: [{size: 5, boundary: clamp}, {size: 5, boundary: clamp}]
  blocked: []
  zones: {}
  placement:
    resample: every_episode
    affordances:
      Job: {type: random, zone: null}
      Bed: {type: random, zone: null}
  spawn: {type: random, zone: null, avoid_affordances: true}

# ---- Everything below says nothing about the world. All of it is required. ----

# brain.yaml
brain:
  description: Small Q-network
  encoder: {type: flat_mlp, hidden: [64], activation: relu, dropout: 0.0, layer_norm: false}
  memory: {type: none}
  head: {type: q, hidden: []}

# learner.yaml
learner:
  algorithm: {type: dqn, gamma: 0.99, double: true, target_sync_updates: 100}
  optimizer:
    type: adam
    learning_rate: 0.001
    weight_decay: 0.0
    schedule: {type: constant}
    adam_beta1: 0.9
    adam_beta2: 0.999
    adam_eps: 1.0e-08
  loss: {type: smooth_l1}
  replay: {type: uniform, capacity: 10000, batch_size: 64, min_size: 500}
  update: {train_frequency: 4, max_grad_norm: 10.0, sequence_length: null}
  behaviour: {type: epsilon_greedy, start: 1.0, end: 0.05, decay: 0.995}

# evaluation.yaml
evaluation:
  seed: 1042
  epsilon: 0.05
  policy_mode: greedy_eval
  reward_metric: extrinsic
  curiosity_initialization: fresh
  curiosity_update_policy: reward_statistics_only

# levels/L0/run.yaml: the only level-scope family
run:
  identity: {seed: 42, worlds: 1, episodes: 2000}
  envelope: {checkpoint_interval: 500, recording: null, output_subdir: L0}
```

Two choices in the sketch are forced by the code:

- **All three variables are meters.** A bounded variable does not have to be a meter, but
  `bars` is a required family (`universe/families.py:389-397`) and no pack anywhere declares
  `meters: []`, so a meter-free level is unverified. Making them meters also lets a student add
  a cost later, since costs can name only meters (`universe/validation/semantics.py:840-843`).
  *Landed since (#121, 00f971ec):* `bars` is deleted and a meter is just a bounded variable, so this choice
  no longer exists; a price may name any bounded variable (q26).
- **The town is a grid, not aspatial.** On an aspatial stratum there is one `INTERACT` action
  (`substrate/aspatial.py:119-140`), every affordance is "on position" for every agent
  (`substrate/aspatial.py:101-110`), and co-located affordances resolve in declaration order,
  the first eligible one winning (`environment/action_executor.py:243`). An aspatial agent
  pressing `INTERACT` would always go to the Job and could never choose the Bed. The aspatial
  version has to spell the job and the bed as two custom actions with `writes`, as
  `configs/test/terminal_goal` spells `ADVANCE`, which loses the idea of a place.

### The honest count

Counted on the sketch without comments, at `main` 07b865072 (scratch count, not a compile):

| Part | Files | Lines | Values written | Values that describe the student's world |
| --- | --- | --- | --- | --- |
| World (experiment through arena) | 12 | 130 | 156 | about 37 |
| Machinery (brain, learner, evaluation, run) | 4 | 29 | 44 | 1 (`episodes`) |
| **Total** | **16** | **159** | **200** | **about 38, one in five** |

"Values that describe the world" are the ids, initial values, bounds, the four effects, the
creep rate, the exhaustion rule's condition and amount, the two terminals and their pay, the
town size and the time limit. Everything else is either vocabulary the compiler insists on or
training machinery. Job and Bed are each named four times (environment, affordances,
curriculum, arena).

The nearest shipped thing to this sketch is `configs/simple`, which has health, money, energy
and sustenance, a WORK and a SLEEP, but no authored terminals (it ends episodes on lethal meter
bounds) and a reward that pays for staying alive. It is 16 files and 346 lines. *Landed since (#121, 00f971ec):*
its lethal bounds are now authored failure terminals and its rates are rules
(`configs/simple/levels/L0_simple/terminals.yaml`, `rules.yaml`); it was not recounted.

### Required fields a student would not understand

Every field below has no default (each DTO forbids extras and declares the field without a
default), so the pack refuses without it. "Would not understand" is a judgement for a high
school student who knows what an agent, a reward and an episode are, and nothing about how a
DQN is trained.

| Family | Fields | Evidence |
| --- | --- | --- |
| `brain` | `description`, `encoder.type`, `encoder.hidden`, `encoder.activation`, `encoder.dropout`, `encoder.layer_norm`, `memory.type`, `head.type`, `head.hidden` | `config/brain_config.py:15-20, 116-139` |
| `learner` | `algorithm.gamma`, `algorithm.double`, `algorithm.target_sync_updates`; `optimizer.type`, `learning_rate`, `weight_decay`, `schedule`, `adam_beta1`, `adam_beta2`, `adam_eps`; `loss.type`; `replay.type`, `capacity`, `batch_size`, `min_size`; `update.train_frequency`, `max_grad_norm`, `sequence_length`; `behaviour.start`, `end`, `decay` | `config/learner_config.py:12-212` |
| `evaluation` | `seed`, `epsilon`, `policy_mode`, `reward_metric`, `curiosity_initialization`, `curiosity_update_policy` | `config/evaluation_config.py:10-20` |
| `run` | `identity.seed`, `identity.worlds`, `envelope.checkpoint_interval`, `envelope.recording`, `envelope.output_subdir` | `config/run_config.py:9-14, 73-78` |
| `variables` | `lifetime`, `semantic_type`, `readable_by`, `writable_by`, `exposed_to`, `normalization` (four sub-fields), `item_profiles` | `config/variables_config.py:54-81, 282-289` |
| `bars` | `depletion.move`, `depletion.interact`, `bounds.lethal_min`, `bounds.lethal_max`, `cascades` | `config/bars_v2_config.py:46-101, 160-169`. *Landed since (#121, 00f971ec):* family deleted; none of these exist |
| `affordances` | `interaction_type`, `available_when`, `requires`, `opening_hours`, `modulations` | `config/affordances_v2_config.py:118-141, 252`. *Landed since (#121, 00f971ec):* `opening_hours` and `modulations` deleted; `traits` (`{}` when unused) is now required (`config/affordances_v2_config.py:171`) |
| `curriculum` | `active_vision`, `vision_range`, `active_temporal`, `day_length`, `enabled_actions` | `config/curriculum_config.py:48-61, 89` |
| `rules` | `phase`, `composition`, `condition` (write level), `clamp`, `effect` | `docs/config-schemas/rules.md`, "Field Reference" |
| `arena` | `resample`, `avoid_affordances`, `boundary`, `blocked`, `zones` | `config/arena_config.py:15-47, 108-118` |
| `stratum` | `temporal_support`, `grid.distance_metric`, `grid.diagonals`, `grid.topology` | `config/stratum_config.py:22-29, 177-181` |
| `actions` | `labels.preset` | `config/actions_config.py:62-75` |
| `drive` | `shaping`, `intrinsic.strategy` | `config/drive_config.py:157-174` |

The four machinery families alone hold 44 required values. The learner by itself is 23.

### Variations a student will try next

These are the edits a student makes in the second hour. Each is checked against today's code.

| Variation | Verdict | Evidence |
| --- | --- | --- |
| "The Job is only open 9 to 5" | Friction. Needs `temporal_support: enabled` in the stratum, `active_temporal: true` and a `day_length` in the curriculum, and that day must be exactly 24 ticks. | `universe/validation/semantics.py:466-503`; `time_in_window` fixes the period at 24 (`world/expression/functions.py:1290`); 24 opening-hour lanes in the affordance token (`universe/dto/token_spec.py:393`). *Landed since (#121, 00f971ec):* hours are an `available_when` conjunct, `time_in_window(time, start, end, period)` with an explicit period (`world/expression/functions.py:2408-2420`), and the opening-hour lanes are gone. *Not built yet: q32 rules that the period comes from `day_length`; the explicit period landed against it and is to be replaced.* |
| "The Bed costs 5 money a night" (`costs: {money: 5.0}`) | Expressible, because `money` is a meter. If the student had declared money as a plain variable, refused. | `universe/validation/semantics.py:840-843`. *Landed since (#121, 00f971ec):* `costs` is deleted; the price is `requires: "money >= 5.0"` plus a leading `modify: money, value: money - 5.0`, on any bounded variable (q26; `configs/default_curriculum/affordances.yaml:8-16`) |
| "Being very tired hurts health" written as a cascade | Blocked as meant. A cascade fires only while its source is *below* the threshold, so a "high is bad" meter like tiredness cannot drive one. Use a rule, as the sketch does. | `vfs/vtc.py:2908` (`condition = f"{source} < {threshold}"`). *Landed since (#121, 00f971ec):* cascades are authored rules with any comparison |
| A cascade or modulation from money, threshold 20 | Blocked: thresholds are capped at 1.0 though compared with the raw value. | `config/bars_v2_config.py:131`; `config/affordances_v2_config.py:216`; `vfs/vtc.py:2908`. *Landed since (#121, 00f971ec):* both are gone; a rule condition or a `let` factor reads the raw value (q26) |
| "Food that goes off" as an item | Friction to blocked: expressions cannot read an inventory (no `has_item`, `count_items`). | read-up §3, Items and Expressions |
| The same world without a map (aspatial) | Friction: the job and the bed must become custom actions. | see above |
| Two students' agents in the same town | Blocked: one agent per world (S1). | `docs/remediation/STATUS.md` §3 (deleted in #125; `CONTRIBUTING.md:120-123` at 00f971ec) |
| Watch it in the viewer | Expressible: the live viewer draws 2-D grids and aspatial worlds. | README, "Live viewer" row |

### Verdict

| Feature | Expressible today? | Evidence |
| --- | --- | --- |
| "Declare an agent" | Friction: there is no agent declaration. Every `scope: agent` variable belongs to the one implied agent of each world. | `vfs/schema.py:48-58`; `config/variables_config.py:60` |
| Health, money, tiredness as bounded variables | Yes | `config/variables_config.py:75-80, 183-210` |
| Tiredness rises each tick | Friction: spelled `recovery.natural` (or a rule) | `config/bars_v2_config.py:55-60`. *Landed since (#121, 00f971ec):* a `phase: tick` rule, the only spelling |
| A job that pays money and adds tiredness | Yes | `config/affordances_v2_config.py:107-115`; `configs/simple/levels/L0_simple/affordances.yaml:18-34` |
| A bed that removes tiredness | Yes; the write is clamped to the variable's bounds | `docs/config-schemas/bars.md`, "Bounds are load-bearing" (deleted with the family in #121; every bounded variable is clamped at `clamp_and_validate`) |
| Exhaustion hurts health | Yes, as a rule; not as a cascade | `config/rules_config.py`; `vfs/vtc.py:2908` |
| One success and one failure terminal, no survival | Yes | `config/terminals_config.py:11-35`; `configs/test/terminal_goal` |
| Reward paid on those terminals | Yes; every authored terminal needs at least one terminal term | `universe/compilers/rewards.py:605` |
| A small grid town | Yes | `configs/simple/levels/L0_simple/arena.yaml` |
| Aspatial town with a job and a bed as places | Blocked as places (first eligible affordance wins) | `environment/action_executor.py:243`; `substrate/aspatial.py:101-110` |
| Train with no Python | Yes, from the command line (`scripts/run_demo.py`) | README, "Quick start" |
| Without understanding DQN | No: 44 required machinery values | tables above |
| Report the success rate | Partly: TensorBoard logs `Episode/Success` only for episodes a terminal ended, so a time-limit cut logs no zero; `evaluate_policy` reports survival steps and `done`/`max_steps`, not which terminal fired | `training/tensorboard_logger.py:324-331`; `demo/policy_evaluation.py:89-90, 161-165` |

**Overall: expressible today, with friction.** The world fits in about 40 values; the pack
takes about 200. The gap is not missing physics. It is required machinery with no starter tier,
a meter vocabulary built for embodied needs ("depletion", "recovery", "lethal", cascades that
fire when a level is low), and no way to read back the outcome the student declared.
*Landed since (#121, 00f971ec):* the meter vocabulary is gone (rules and terminals instead); the machinery and
the missing read-back remain.

---

## 2. Zyjkl

**Goal:** show that an experiment is only "what are you measuring and what are you calling
done", on "a 0-dimensional stratum with one single meter called zyjkl".

**What is measured:** ticks until zyjkl reaches 10, and the share of episodes that get there
before the time limit.

**What counts as done:** `zyjkl >= 10`, declared as a success terminal. There is no failure
terminal and no lethal bound; an episode that does not get there is cut at the time limit.

### Pack sketch

> **Not yet a compiled pack (q22); written in the 07b865072 grammar.** Removed on 12 Dec (#121)
> and used below: the `bars:` block (zyjkl needs no rate entry at all at 00f971ec: with no
> depletion there is no rule, and with no lethal bound there is no failure terminal) and
> `modulations: []` in `affordances` (drop it). The `variables` and `affordances` wrappers also need
> `traits: {}`. The comment that a meter must be exposed is stale: a meter is now a plain bounded
> variable and `exposed_to` is separate (q28), so zyjkl can be hidden (`exposed_to: []` with
> `normalization: null`; `config/variables_config.py:129-130` at 00f971ec).

Three files: one for the world, one for the machinery, and the level's `run`.

```yaml
# world.yaml
experiment:
  version: "1.0"
  experiment_name: zyjkl
  metadata: {name: zyjkl, description: One meter, one action, a declared done.}
---
stratum:
  substrate: {type: aspatial, aspatial: {}}
  temporal_support: disabled
---
environment:
  version: "1.0"
  affordances: []
---
variables:
  version: "1.0"
  item_profiles: []
  declarations:
  - id: zyjkl
    scope: agent
    type: scalar
    lifetime: episode
    semantic_type: custom
    readable_by: [engine, agent]
    writable_by: [engine]
    exposed_to: [agent]           # a meter must be exposed: zyjkl cannot be hidden from the agent
    initial_value: 0.0
    bounds: [0.0, 10.0]
    normalization: {kind: minmax, clip: true, min: 0.0, max: 10.0}
---
actions:
  version: "1.0"
  custom_actions:
  - name: PUSH
    description: Add one to zyjkl
    when: "true"
    writes:
    - {variable_id: zyjkl, expression: "zyjkl + 1.0", condition: null, composition: overwrite,
       phase: after_interactions, priority: 0, clamp: null, telemetry_label: push}
  labels: {preset: gaming}
---
bars:
  version: "1.0"
  meters:
  - name: zyjkl
    depletion: {passive: 0.0, move: 0.0, interact: 0.0}   # FRICTION: "move" and "interact" rates are required in a world with no movement
    recovery: {natural: 0.0}
    bounds: {lethal_min: false, lethal_max: false}         # FRICTION: "lethal" must be denied explicitly
  cascades: []
---
affordances: {version: "1.0", affordances: [], modulations: []}
---
terminals:
  conditions:
  - {id: reached_ten, when: "zyjkl >= 10.0", outcome: success}
---
drive:
  extrinsic:
  - {id: reached_ten_pay, kind: terminal, terminal: reached_ten, when: "true", value: "1.0"}
  shaping: []
  intrinsic: {strategy: none}     # deliberate: adaptive_rnd would anneal on survival time (see below)
---
curriculum:
  active_vision: global           # FRICTION: vision has no meaning at rank 0, but is required
  vision_range: null
  active_temporal: false
  day_length: null
  episode: {time_limit: 50}
  enabled_affordances: []
  enabled_actions: {custom: [PUSH]}

# machinery.yaml: brain, learner and evaluation as in the Schoolyard sketch (17 lines, 38 values)

# levels/L0/run.yaml
run:
  identity: {seed: 42, worlds: 1, episodes: 200}
  envelope: {checkpoint_interval: 100, recording: null, output_subdir: L0}
```

Counted the same way: 89 lines and about 115 values to say "one number, one button, done at
ten". The world part is 69 lines; about 10 of its values (the id, the bounds, the initial
value, the action's expression, the terminal and its pay, the time limit) are the idea.

`configs/test/terminal_goal` is already almost this experiment: aspatial, a `fuel` meter that
drains and a `progress` variable that an `ADVANCE` action raises, a success and a failure
terminal, `intrinsic: {strategy: none}`. Five test modules compile or step it (for example
`tests/test_townlet/unit/universe/test_compiler_check.py`). That is the strongest evidence that
zyjkl is expressible today.

With one action there is nothing to choose, so the literal zyjkl is a plumbing test: it shows the
engine runs a world with no space, no survival and no affordances, and ends it on a declared
condition. The smallest learnable variant adds one more custom action, `PULL`
(`zyjkl - 1.0`). Whether the compiler accepts a level whose only legal action is one custom
action (INTERACT is disabled when no affordance is deployed, `universe/compilers/actions.py:71,
87-88`) is not verified.

### Where survival still leaks in

The pack never mentions survival. Four places in today's code still read it:

| Site | What it reads | Effect on zyjkl | Evidence |
| --- | --- | --- | --- |
| Curriculum completion clock | `survival_time / planned_horizon` per counted episode; a time-limit cut counts (only `budget`, `shutdown` and `checkpoint` cuts are skipped) | A perfect agent (done in 10 of 50 ticks) scores 0.2; an agent that never gets there scores 1.0. The clock reads success backwards. The static curriculum never changes the world, so this is a fault in the clock's state today, not in training. | `curriculum/completion.py:172-177`; `curriculum/static.py:20`; `training/episode.py:21` |
| Curriculum stage info and transition log | `survival_rate`, `survival_baseline`, `learning_progress` derived from that fraction | Latent: the only readers are the transition log and its TensorBoard scalars, and the static curriculum never emits a transition (`transition_events` is only ever reset to `[]`), so nothing plots it today. A curriculum that advanced on it would advance as the agent got worse at zyjkl. | `curriculum/completion.py:48, 80, 294, 410-431`; `demo/runner.py:1992-1998`; `training/tensorboard_logger.py:374-380` |
| Adaptive RND curiosity annealing | anneals when the variance of recent survival times is low and their mean is above `min_survival_fraction` of the horizon | An agent that finishes fast never anneals its curiosity; one that dawdles to the cap does. Avoided here only by choosing `strategy: none`. | `exploration/adaptive_intrinsic.py:211-244`; `exploration/scoped_curiosity.py:994-996`; the knobs are named `min_survival_fraction` and `survival_window` (`config/drive_config.py:96-97`) |
| Evaluation (not held out: it scores the training roster; q56 ruled, not built) | `survival_steps` per world and `mean_survival_steps`; `end_reason` is only `done` or `max_steps` | The report cannot say whether `reached_ten` fired; for zyjkl, "survival steps" is ticks-to-done under the wrong name. | `demo/policy_evaluation.py:49-57, 89-90, 161-165` |

The authored terminal outcome is carried on every episode event
(`training/episode.py:45, 66`) but only TensorBoard reads it, and only for episodes a terminal
ended (`training/tensorboard_logger.py:324-331`).

### Verdict

| Feature | Expressible today? | Evidence |
| --- | --- | --- |
| A 0-dimensional stratum | Yes (`aspatial`, rank 0) | `config/stratum_config.py:108-111, 166-174`; `substrate/aspatial.py:36-42` |
| One variable called zyjkl | Yes; any identifier but `tick`, `agent_id`, the effect locals, `self`, `target` and the keywords | `world/expression/references.py:55-90` |
| zyjkl as a meter | Yes, but it must be exposed and needs six rate fields, two of them about movement and interaction | `docs/config-schemas/bars.md`, "A meter is a variable"; `config/bars_v2_config.py:46-101`. *Landed since (#121, 00f971ec):* a meter is a bounded variable with no rate fields; zyjkl needs only its declaration |
| zyjkl hidden from the agent | Not as a meter. As a plain variable it can be hidden, but then the level has zero meters, which no pack does (unverified) | `config/variables_config.py:126-127`; `universe/families.py:389-397`. *Landed since (#121, 00f971ec):* yes: `exposed_to: []` with `normalization: null` (q28; `config/variables_config.py:129-130`) |
| One action that changes zyjkl | Yes | `config/actions_config.py:42-45`; `vfs/schema.py:284-365` |
| A declared "done" with no survival | Yes | `config/terminals_config.py`; `configs/test/terminal_goal` |
| A declared measure | No: the only declarable outputs are reward terms and terminals | no measure family in `universe/families.py:317-452` |
| Success rate in the evaluation report | No | `demo/policy_evaluation.py:161-165` |
| Curriculum and curiosity free of survival | No | table above |
| Watch it | Yes: the live viewer draws aspatial worlds | README, "Live viewer" row |

**Overall: expressible today.** The world compiles from declarations that say nothing about
survival, and the engine ends the episode on the declared condition. The survival assumption
has retreated to the edges: the curriculum clock, curiosity annealing and the evaluation report.
The remaining embodied vocabulary in the declaration itself is `bars` (movement and interaction
rates, lethal flags) and the curriculum's vision fields. *Landed since (#121, 00f971ec):* `bars` is gone, so
only the vision fields remain (q62 makes them defines in `level.yaml`, not built).

---

## 3. Stellaris-like

**Goal:** a small 4X-style economy: four empires, each a group of resource variables, run by
competing brains, judged by group-level measures.

This is a sketch, not a pack. It is the case that motivated the kit, and it is expected to be
blocked. The point is to list exactly what blocks it and which planned document owns each fix.

**What would be measured:** per empire, minerals and alloys over time; per brain, the mean
wealth of the empires it drives; for the galaxy, "average minerals of every empire still in the
game", where "still in the game" is an authored predicate, not an engine concept.

**What would count as done:** an empire reaching a dominance threshold (success for that
empire), or the galaxy's total alloys reaching zero (failure for everyone).

### Sketch

> **A sketch, not a pack, and not yet compiled (q22); written in the 07b865072 grammar.** Removed
> on 12 Dec (#121) and used below: affordance `costs` (at 00f971ec a price is a `requires`
> conjunct plus a leading command, on any bounded variable, so `galaxy_credit` is no longer
> refused for not being a meter), `modulations: []`, and the `bars:` block with its cascade (now a
> rule such as `condition: "alloys > 50.0"` writing `influence`, with a raw threshold, q26).
> Removed on 13 Dec (#125): `for_each ... as:`. `sum_agents` exists at 00f971ec (landed 13 Dec
> against q27), admitted only in global expression variables and in rules with a global or
> affordance target, so `galaxy_alloys` would be accepted and the `galaxy_collapse` terminal would
> read `galaxy_alloys` by name. Under S1 each reduction equals its argument. The ruled spelling is
> a filtered reduction, `sum_over(empire, alloys, where: ..., empty: 0.0)`, not built. The landed
> `mean_agents` takes no `where:`, so the measure line's spelling has no landed form either.
> YAML comments below that cite `docs/remediation/STATUS.md` §3 name a file deleted in #125; the S1
> rule is `CONTRIBUTING.md:120-123` at 00f971ec.

Lines in today's spelling carry no marker if they would be accepted. Lines with no spelling today
use an illustrative spelling and are marked `BLOCKED`. The illustrative spellings are not a
design; `AGENTS.md` and `EXPERIMENTS.md` own the real ones.

```yaml
variables:
  version: "1.0"
  item_profiles: []
  declarations:
  # One row per agent: expressible, but every world holds exactly one agent (S1).
  - {id: minerals,  scope: agent, type: scalar, lifetime: episode, semantic_type: custom,
     readable_by: [engine, agent], writable_by: [engine], exposed_to: [agent],
     initial_value: 100.0, bounds: [0.0, 10000.0],
     normalization: {kind: minmax, clip: true, min: 0.0, max: 10000.0}}
  - {id: alloys, ...}             # same shape as minerals
  - {id: influence, ...}
  # Per-planet state, with planets as affordances: expressible (affordance-scope variables, #83).
  - {id: planet_output, scope: affordance, type: scalar, ...}
  - id: planet_owner
    scope: affordance
    type: agent_ref               # BLOCKED: an agent_ref is world-local and the world has one agent; a fixed row is refused (config/variables_config.py:230-235)
    lifetime: episode
  - id: galaxy_alloys
    scope: global
    expression: "sum_agents(alloys)"   # BLOCKED: no reduction across agents (#117); no sum_agents in src/
  - id: rival_minerals_seen
    readable_by: [engine, agent, ally] # BLOCKED: readers are engine and agent only, writers engine only (vfs/access_policy.py:16-21; config/variables_config.py:64-66)

agents:                           # BLOCKED: no such family; the vocabulary is closed (universe/families.py:317-452)
  - {group: empire, count: 4, variables: [minerals, alloys, influence]}   # BLOCKED: several agents per world (S1, docs/remediation/STATUS.md §3; vfs/schema.py:51-53)

brains:                           # BLOCKED: brain is a singleton per level (universe/families.py:340-349); one Q-network serves every world (population/vectorized.py:404)
  - {id: hawk, agents: [empire_0, empire_1]}             # BLOCKED: no pairing of agents to brains
  - {id: dove, agents: {random: 2, seed: 7}}             # BLOCKED: no brain scoping (all, half, one, random set)
learners:                         # BLOCKED: learner is a singleton per level (universe/families.py:420)
  - {brain: hawk, ...}

actions:
  version: "1.0"
  custom_actions:
  - name: MINE                    # expressible
    description: Mine
    when: "true"
    writes:
    - {variable_id: minerals, expression: "minerals + 5.0", condition: null, composition: additive_delta,
       phase: after_interactions, priority: 0, clamp: null, telemetry_label: mine}
  - name: RAID                    # BLOCKED: a write lands on the acting world's agent row only; no pair scope (config/rules_config.py:38-40; docs/remediation/STATUS.md §3)
    description: Take minerals from the nearest rival
    when: "true"
    writes:
    - {variable_id: minerals, target: nearest_rival, ...}   # BLOCKED: no target agent; `target` is not a write field (vfs/schema.py:318)
  labels: {preset: gaming}

affordances:
  version: "1.0"
  affordances:
  - name: Shipyard
    costs: {alloys: 50.0}         # expressible: alloys is a meter of this level
    ...
  - name: Galactic_Market
    costs: {galaxy_credit: 10.0}  # BLOCKED: costs name only meters of the level (universe/validation/semantics.py:840-843)
    ...
  modulations: []

bars:
  version: "1.0"
  meters: [...]                   # minerals, alloys, influence: expressible
  cascades:
  - {source: alloys, target: influence, threshold: 50.0, strength: 0.01}   # BLOCKED: threshold capped at 1.0 (config/bars_v2_config.py:131) though compared with the raw value (vfs/vtc.py:2908)

effects:
  effect_definitions:
  - id: galactic_crisis
    ...
    - for_each: all_agents        # accepted, but resolves to the one agent of the world (effects/collections.py:13-15); `as:` is never bound (config/effects_config.py:141)

terminals:
  conditions:
  - {id: dominance, when: "minerals >= 5000.0", outcome: success}            # expressible, per empire
  - {id: galaxy_collapse, when: "sum_agents(alloys) <= 0.0", outcome: failure}   # BLOCKED: #117

measures:                         # BLOCKED: no measure family; evaluation summarises survival steps and reward (demo/policy_evaluation.py:161-165)
  - {id: mean_wealth_in_game, value: "mean_agents(minerals, where: in_game)", per: brain}

evolution:                        # BLOCKED, and itself only a proposal: population/base.py:4-5 promises "genetic reproduction"; nothing implements it
  - {select: tournament, fitness: mean_wealth_in_game, elite: 1}

compare:                          # BLOCKED: no comparison of two experiments; evaluate_policy measures one checkpoint (demo/policy_evaluation.py:15-16)
  - {a: hawk_vs_dove, b: dove_vs_dove, measure: mean_wealth_in_game}
```

### What is expressible today: "Stellaris solitaire"

Strip out every `BLOCKED` line and what remains is one empire alone in its galaxy: resources as
meters, planets as affordances with per-planet state, mining and building as actions and
affordances, dominance as a success terminal. `run.identity.worlds: 4` gives four such
galaxies side by side, all driven by one shared brain, none able to see or touch the others.
That is a valid single-agent economy experiment. It is not the Stellaris problem, which is about
the interaction between empires.

### Verdict

| Feature | Expressible today? | Blocked by | Owning document |
| --- | --- | --- | --- |
| Empire resources as variables | Yes | | |
| Planets with per-planet state | Yes (affordance scope) | | `VFS.md` |
| Several empires in one world | No | S1: the batch is N independent single-agent worlds (`docs/remediation/STATUS.md` §3, deleted in #125, now `CONTRIBUTING.md:120-123`; `vfs/schema.py:51-53`); `configs/L5_multi_agent/experiment.yaml` says so of itself | `AGENTS.md` (agent model, path from S1), `RUNTIME.md` (batch layout, population), `STRATA.md` (placement of several agents) |
| Different kinds of agent (empires, fleets) with their own variables and actions | No | `scope: agent` gives every agent every agent variable; one action set per pack (`universe/families.py:330-339`) | `AGENTS.md` (agent = instanced variable group + brain + action set) |
| A planet owned by an empire | No | `agent_ref` is world-local (`config/variables_config.py:230-235`) | `AGENTS.md`, `VFS.md` |
| Galaxy totals and group fitness | No | no cross-agent reduction, #117. *Not built yet: main 00f971ec has `sum_agents` and family (landed 13 Dec against q27; meaningless under S1); they are to be replaced by filtered `*_over` reductions* | `EXPERIMENTS.md` (group reductions), `VFS.md` (expression language) |
| Competing brains; brain scoped to all, half, one or a random set; explicit pairings | No | brain and learner are level singletons; one Q-network (`population/vectorized.py:404`) | `AGENTS.md` (binding, scoping, pairings), `BAC.md` |
| Each brain optimising only its own agents' reward | No (ruled in q3: each agent's reward from its own row; team terms only where declared) | as above | `BAC.md`, `EXPERIMENTS.md` |
| Allies seeing each other's resources | No | access roles are `engine` and `agent` only (`vfs/access_policy.py:16-21`) | `VFS.md` |
| Raiding or trading with a rival | No | no write to another agent's row; no pair scope | `AGENTS.md`, `VFS.md`, `UAC.md` |
| A cost paid from a non-meter pool | No | `universe/validation/semantics.py:840-843`. *Landed since (#121, 00f971ec):* yes: a price is a `requires` conjunct and a command on any bounded variable (q26) | `UAC.md` |
| Cascades on resources above 1.0 | No | `config/bars_v2_config.py:131`, `vfs/vtc.py:2908`. *Landed since (#121, 00f971ec):* yes: a cascade is a rule with a raw threshold (q26) | `UAC.md` |
| A galaxy-wide event touching every empire | No (accepted, one row) | `effects/collections.py:13-15`; `for_each ... as:` deleted in #125 | `RUNTIME.md` (effects runtime), `AGENTS.md` |
| Declared measures, per brain and per galaxy | No | no measure family | `EXPERIMENTS.md` |
| Selection and evolution of brains | No | nothing implements `population/base.py:4-5` | `EXPERIMENTS.md` (operator set ruled in q21, after per-brain learners) |
| Comparing hawk-vs-dove against dove-vs-dove | No | `demo/policy_evaluation.py:15-16` | `EXPERIMENTS.md` |

**Overall: blocked.** One fact, S1, blocks most of the list by itself, because every other
missing piece (reductions, pairings, ownership, access roles, raids) needs a second agent in the
world to mean anything. The rest are separate gaps that would remain after S1 is lifted.

---

## What the three say about the gaps

Ordered by how many of the three experiments each gap touches. "Blocks" means the experiment
cannot be written as intended; "friction" means it can, at a cost to the author.

| Gap | Experiments touched | Kind | Evidence | Owning document |
| --- | --- | --- | --- | --- |
| No starter tier for brain, learner, evaluation and run: 44 required values no student understands | 3 (all) | Friction | Schoolyard count above | `EXPERIMENTS.md` (settings tiers), `BAC.md` |
| No declared measure; evaluation reports survival steps and reward, not the declared terminal outcome | 3 (all) | Blocks the "what are you measuring" half | `demo/policy_evaluation.py:89-90, 161-165`; `training/tensorboard_logger.py:324-331` | `EXPERIMENTS.md` |
| No way to compare two experiments of similar design | 3 (all; each is naturally run as A against B) | Blocks the kit's stated purpose | `demo/policy_evaluation.py:15-16` | `EXPERIMENTS.md` |
| Curriculum clock and curiosity annealing read survival time | 3 (any pack with a success terminal) | Latent for the clock (static curriculum, no transitions); live for `adaptive_rnd` curiosity; would block a real curriculum | `curriculum/completion.py:177`; `curriculum/static.py:20`; `exploration/adaptive_intrinsic.py:211-244` | `EXPERIMENTS.md` (done), `RUNTIME.md` (clock and curiosity runtime) |
| Meter vocabulary assumes an embodied "high is good" need: required move and interact rates, `recovery` as the only per-tick rise, `lethal_*` flags, cascades that fire below a threshold, thresholds capped at 1.0 | 3 (Schoolyard tiredness, zyjkl rates, Stellaris cascades) | Friction; blocks cascades on wide resources. *Landed since (#121, 00f971ec):* closed: meters are variables, rates and cascades are rules, lethal bounds are terminals (q12 still wants a template to bring a survival vocabulary back, not built) | `config/bars_v2_config.py:46-69, 131`; `vfs/vtc.py:2908` | `UAC.md` |
| One agent per world (S1) | 1 (Stellaris; also the Schoolyard "two students" variation) | Blocks | `docs/remediation/STATUS.md` §3 (deleted in #125; `CONTRIBUTING.md:120-123` at 00f971ec) | `AGENTS.md`, `RUNTIME.md`, `STRATA.md` |
| No reductions across agents (#117) | 1 | Blocks | no `sum_agents` in `src/`. *Not built yet: `sum_agents` and family landed 13 Dec against q27 (`world/expression/functions.py:1602-1638`), unfiltered; to be replaced by filtered `*_over`* | `EXPERIMENTS.md`, `VFS.md` |
| No brain scoping or pairings; one learner | 1 | Blocks | `universe/families.py:340-349, 420`; `population/vectorized.py:404` | `AGENTS.md`, `BAC.md` |
| Binary access control | 1 | Blocks | `vfs/access_policy.py:16-21` | `VFS.md` |
| Costs name only meters | 1 (2 if a Schoolyard student declares money as a plain variable) | Blocks. *Landed since (#121, 00f971ec):* closed (q26) | `universe/validation/semantics.py:840-843` | `UAC.md` |
| No evolution primitives | 1 | Blocks (operator set ruled in q21, not built) | `population/base.py:4-5` | `EXPERIMENTS.md` |
| Aspatial `INTERACT` takes the first eligible affordance | 1 (Schoolyard aspatial variant) | Friction | `environment/action_executor.py:243`; `substrate/aspatial.py:101-110` | `STRATA.md`, `UAC.md` |
| Opening hours need a 24-tick day | 1 (Schoolyard variation) | Friction. *Landed since (#121, 00f971ec):* `time_in_window` takes an explicit period (`world/expression/functions.py:2408-2420`). *Not built yet: q32 rules the period comes from `day_length`* | `universe/validation/semantics.py:466-503`; `world/expression/functions.py:1290` | `STRATA.md`, `UAC.md` |

Two things stand out. First, the three gaps that touch every experiment are not world physics at
all: they are the experiment layer (measure, compare, starter tier). The world half of the kit is
broadly able to say what a student or a zyjkl author means. Second, the Stellaris case is
dominated by one ruling, S1, so `AGENTS.md` is the critical path for the motivating example.

### Hidden defaults met along the way

The "no hidden defaults" rule is mostly honoured: every family the sketches use requires its
fields. Three exceptions turned up, all in modules the defaults linter whitelists as "To clean up"
(`.defaults-whitelist.txt:131-134`):

- an affordance's `costs` and `costs_per_tick` default to `{}`, `opening_hours.schedule` to `[]`
  and `duration_ticks` to `None` (`config/affordances_v2_config.py:58-60, 96-103, 125-129`).
  *Landed since (#121, 00f971ec):* `costs`, `costs_per_tick` and `opening_hours` are deleted;
  `duration_ticks=None` stays (`config/affordances_v2_config.py:82-86`), refused where a
  multi-tick interaction lacks it;
- a custom action's `source_affordance` defaults to `None` and `writes` to `[]`
  (`config/actions_config.py:35-45`);
- a rule write's `phase`, `priority` and `telemetry_label` are derived from the rule when
  omitted (`docs/config-schemas/rules.md`, "Field Reference").

None changes behaviour in a surprising way ("no cost", "no writes"), but each is a default the
student never sees. `EXPERIMENTS.md` (settings tiers) is the place to rule on them. q18 rules that
the compiler enforces no hidden defaults, with the item, action and rule defaults removed in the
next schema move. *Not built yet: at 00f971ec the action and rule defaults above remain.*

---

## Open questions for John

> **Open question for John:** should brain, learner, evaluation and run have a "starter" tier?
> A starter that the compiler fills in silently would be a hidden default. One that stays
> explicit might be either (a) a named, versioned starter the pack selects in one line (for
> example `learner: {starter: small_dqn_v1}`), which the compiler expands and records in the
> artifact so `inspect` shows every value, or (b) a command that writes the full machinery files
> into the pack for the student to see and edit. Both keep every value visible; (a) keeps the
> pack short, (b) keeps the pack self-contained. Which, if either, fits the rule?

> **John's ruling (12 Dec 2026, CHANGES.md q17):** Both: a pack selects a named, versioned starter in one line, which the compiler expands, records in the artifact and shows in `inspect`; and a command writes the starter's full files into the pack for a student to see and edit. This is the shorter on-ramp.

> **Open question for John:** which settings tier does each machinery family belong to? A
> reading of the three-tier rule would put `learner`, `brain`, `evaluation` and
> `run.envelope` in operator config ("stuff you probably shouldn't change but might anyway"),
> and `run.identity` (seed, worlds, episodes) in user settings. Today all of them live in the
> pack beside the world's defines, and `run` is level scope. Is that mapping right, and should
> the tiers be separate files or separate sections?

> **Answered (12 Dec 2026, CHANGES.md q15):** a tier is a property of each field, not of a file or section; operator config may live outside the pack, with every value recorded in the run.

> **Open question for John:** are these three the right yardstick? Two candidates for a
> fourth: an "A against B" pair (the same world with two reward designs, compared on one
> declared measure), since comparing is half the kit's stated purpose and none of the three
> tests it alone; and an items-and-effects experiment, since no shipped pack exercises either.

> **Open question for John:** should the reference experiments live in the repo as packs
> (for example under `configs/reference/`, beside `model_pack`) and be compiled in CI, so the
> audit is re-run on every landing? Zyjkl and Schoolyard could be added today; Stellaris would
> be a list of expected refusals until `AGENTS.md` lands.

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q22):** The three reference experiments become packs compiled in CI, as the remediation's yardstick. The yardstick also gains an A-against-B pair (decided 12 Dec 2026).
> *Not built yet: no reference pack exists beyond `configs/reference/model_pack` at 00f971ec.*

> **Open question for John:** should the meter vocabulary stay embodied? `bars` names
> movement and interaction rates, "recovery" and "lethal" bounds, and cascades that fire when a
> level is low. A neutral spelling (per-tick rate, per-action rates keyed by action name, any
> authored terminal in place of lethal flags, cascades with a comparison) would let tiredness
> and zyjkl read as they mean. This is a `UAC.md` question; the pending token hash move (meter
> token folding into `variable_element`) has not landed (`universe/dto/token_spec.py:136`) and may
> be the natural moment. *Landed since (#121, 00f971ec):* the token hash move landed with meters as variables.

> **John's ruling (12 Dec 2026, CHANGES.md q28):** The meter vocabulary becomes neutral (per-tick rate, per-action rates keyed by action, authored terminals for lethal, cascades with a comparison), with the token hash move; and a meter may be hidden from the agent, since existence and exposure are separate.
> *Landed since (#121, 00f971ec):* built, more neutrally than ruled: there is no meter vocabulary left. A
> meter is a bounded variable, its rates and cascades are authored rules, its lethal bound is an
> authored failure terminal, and its observation token is `variable_element`.

## Not verified

- No pack was compiled. The Schoolyard and zyjkl sketches were checked against the DTOs and
  validators named above, and their counts were taken from scratch copies with a YAML parser.
- A level with zero meters (`bars: {meters: []}`) appears in no pack; whether it compiles is
  unknown. *(Moot since #121: there is no `bars` family.)*
- A level whose only legal action is one custom action (literal zyjkl) is not verified.
- Whether a meter can be the target of a custom action's write was read from
  `docs/config-schemas/rules.md` ("a write to a bounded variable commits exactly as an action
  write does"), not from a pack: `configs/test/terminal_goal` writes a non-meter.
- #117 is a GitHub issue named in the read-up; it is not referenced in the repo, and the issue
  text was not read.
