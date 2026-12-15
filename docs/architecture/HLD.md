# Townlet (Hamlet): High-Level Design

Document date: 2026-12-11, updated 2026-12-13 for main 00f971ec.
Status: Decided design. Rulings are John's, 11-13 Dec 2026, numbered as in
[OPEN_QUESTIONS](OPEN_QUESTIONS.md) (decisions log: [CHANGES](CHANGES.md)).

File:line evidence cites main 07b865072 (11 Dec) unless it names 00f971ec. *Landed since* notes
mark what PRs #121-#125 changed on 12-13 Dec; where a note and older text disagree, the note is
current.

This is the top of the architecture tree. Where a document in this set and `README.md`
disagree about what ships, README wins; where either disagrees with `src/townlet/`, the source
wins. Every document in the set separates what is **built** from what is **target design**, with
a status table near its top and `(target, not built)` on target headings. Undecided points are
marked `> **Open question for John:**` or `> **Proposal (not decided):**`.

---

## 1. What Hamlet is for

Hamlet (package `townlet`) is **a kit for building any deep-RL experiment out of declared
primitives and comparing it against another of similar design**, without writing Python. A world,
a mind and an experiment are written as YAML, compiled into one frozen, hash-stamped artifact and
run on PyTorch tensors.

The motivation, in John's words: watching the Stellaris developers "flail around when they have
a perfect (admittedly complex) DRL problem to train on". The strategic intent: "give game
designers and high school students a way to play around with DRL without having to learn
Python".

### 1.1 Three users

| User | What they want | What it asks of the design |
| --- | --- | --- |
| **Students and game designers** | "Just declare an agent, health, money, tiredness and then give them a job and a bed." End state: a web front end that writes the configs, so "a kid in year 10 could literally make that and then get into AI before they realise it's just maths". | No Python anywhere; short packs through templates (PRIMITIVES.md); every diagnostic located and readable, so a front end can show it. The front end is a downstream consumer of the schema and the compiler's diagnostics, not designed here. |
| **Professional game developers** | Build "the lightest possible version of Stellaris", pre-train, then plug the model into the real game for further training. Hamlet provides a guide, not an integration layer. | A stable observation/action contract and an export path (EXPORT.md). |
| **Pro/am researchers** | Try a throwaway idea without setting up an environment. "Zero setup means take 20 minutes to write out a config and then send it." | Declared measures, side-by-side comparison and reproducibility (EXPERIMENTS.md). |

The **20-minute budget** is the concrete authoring target. Today the high-school pack takes 16
files and about 159 lines, mostly training machinery rather than world
(REFERENCE_EXPERIMENTS.md §1).

### 1.2 Design rules

- **The design test:** can someone express this in a config pack? If only by editing Python, that
  is a product defect, not a shortcut. The engine never branches on a variable's name.
- **No hidden defaults.** Every setting lives in exactly one of three tiers: a **define** ("just
  the physics of the world"), **operator config** ("stuff you probably shouldn't change but might
  anyway") or **user settings**. A tier attaches to each field (q15). The tier mechanism is not
  built; EXPERIMENTS.md §5 and COMPILER.md §11 hold the design and the mapping.
- **No built-in survival.** An experiment declares "what are you measuring and what are you
  calling done". On a 0-D stratum with one meter called `zyjkl` there is nothing to survive.
- **Primitives in core, value-add in templates.** Core is a small language; conveniences such as
  an inventory are templates built from it, like C and its standard library (PRIMITIVES.md).
  John's ruling (12 Dec 2026): a template (his proposed name, a molecule) is made only of
  primitives (atoms); users write libraries of them in markup, never Python, and anything they
  cannot build is a gap in the primitive library.
- **No backward compatibility yet.** John's policy (12 Dec 2026): "we start worrying about
  backwards compatibility when we have a working product that people are using". Until then a
  breaking change to packs, hashes, checkpoints or the schema is made in one step, with no
  migration path, shim or old-version support; packs are updated alongside it.
- **The demonstration world is not the product.** `configs/default_curriculum` (the survival
  town) must be authored like any user's pack; its content must not harden into the framework.

---

## 2. The five pillars and the kit around them

John's framing: **VFS, BAC, UAC, Strata and the compiler are the high-level designs.** CAC joined
them as a sixth pillar by ruling (q45, below). The rest is the kit that runs and measures
experiments built from them.

| Pillar | Question | Authored in | Document |
| --- | --- | --- | --- |
| **Strata** | Where can things be? Space itself, from 0-D to N-D | `stratum` (pack), `arena` (level) | STRATA.md |
| **UAC**, Universe as Code | What exists, and how does it change? Variables, affordances, effects, items, actions, rules, terminals, drive | the world families | UAC.md |
| **VFS**, Variable & Feature System | The typed state, observation and transition ABI everything in UAC compiles to | (compiled from UAC) | VFS.md |
| **BAC**, Brain as Code | How does an agent think and learn? Encoder, memory, head; learner | `brain` (pack, replaceable per level), `learner` (level) | BAC.md |
| **Compiler** | One pack in, one frozen hash-carrying artifact out; refuse what can't work, report what looks wrong | (all of it) | COMPILER.md |

Around them, documented in this set for the first time:

| Document | Covers |
| --- | --- |
| AGENTS.md | The agent model: an instanced variable group + a bound brain + an action set; brain binding and scoping; the path from S1 |
| EXPERIMENTS.md | Measures, "done", comparing experiments, settings tiers and starters, evolution (proposal) |
| CAC.md | Curriculum as Code, the sixth pillar (q45): the drift plan that changes an experiment during a run, its limits, stage checking and provenance |
| PRIMITIVES.md | What a primitive is, a candidate catalogue, templates as a namespaced, versioned standard library |
| RUNTIME.md | How one training run executes: environment, population, learner, custody and resume, telemetry, evaluation |
| EXPORT.md | The observation/action contract an outside game must meet, and what a guide would need |
| REFERENCE_EXPERIMENTS.md | Three small experiments (Schoolyard, Zyjkl, Stellaris-like) audited line by line against today's code; ruled to become packs compiled in CI, plus an A-against-B pair (q22; not built) |

**DAC**, Drive as Code (rewards as declared terms), is a UAC surface, not a sixth pillar.

**Sixth pillar: CAC, Curriculum as Code** (John, 11 Dec 2026, "to go with UAC and BAC"; ruled a
pillar with its own compile step and record on 12 Dec 2026, q45; target, not built). It owns
how an experiment changes while it runs: a drift plan of stages and controls ("first the world starts off with 5 people", then self-play, brain rotation and more
agents and affordances). It supersedes today's `curriculum/` module, whose `StaticCurriculum`
never leaves its first stage. Document: CAC.md.

### 2.1 The agent, in one paragraph

An agent is not an embodied unit at a location with HP. It is **an instanced variable group + a
bound brain + an action set** (John confirmed this on 11 Dec 2026). Items and affordances are
variable groups without a brain. A brain can be scoped to all, half, one or a random set of the
agents, and the user can nominate pairings explicitly. Today none of the binding exists, and the
**S1 ruling** (2026-10-25; now the design rule "Worlds are independent" in `CONTRIBUTING.md`)
makes every batch N independent single-agent worlds:
world *i*'s agent is row *i*, and one network, learner and replay serve them all. AGENTS.md
separates the path into step B (several agents per world) and step A (several brains). John ruled
on 11 Dec 2026 that **several agents per world comes first**, so step B is next and lifts S1;
step A, several brains, follows it (AGENTS.md §5). Several brains can **cooperate** (sharing one
agent's work, such as four brains each driving one limb of a robot, or passing information, such
as one brain choosing a drink and another pouring it) or **compete** (each playing its own
agents). John ruled on 11 Dec 2026 that both stay on the list, in this order: one brain per
agent, several brains cooperating inside one agent, then several brains competing inside one
agent; competing across agents stays on the list too (AGENTS.md §4.1, BAC.md §4.4). For "one brain
per agent", the user picks a shared network or a network per agent, as a required setting with no
default; both must exist, and self-play is the case for shared.

---

## 3. One artifact and the provenance contract

### 3.1 The pipeline

`UniverseCompiler.compile` runs nine stages, numbered by `CompilationStage`
(`universe/stages.py:8-26`): preflight, parse, limits, semantics, symbols, resolve, shared,
levels, emit (COMPILER.md §2). There is no optimization stage. **Nothing reads YAML past compile
time**: the runtime is built from the artifact through `CompiledUniverse.create_environment(...)`.

The compiler discovers declarations by wrapper and scope. In 0.2.1 each level supplies one
`level:` declaration, conventionally in `levels/<id>/level.yaml`. It defines the level's
vision and clock, names the enabled actions and affordances, and sets the episode cap.
The [level settings](../config-schemas/declarations.md#level-settings) gate resume.

`compile` compiles the whole pack. *Landed since (#124, 00f971ec):* one artifact per pack (#19).
`UniverseCompiler().compile(pack, *, use_cache, write_cache)` (`universe/compiler.py:143`)
compiles every level into one `CompiledUniverse`; `primary_level` and the CLI's `--primary-level`
are deleted; each level carries its own `brain_hash`; the cache is one file per pack,
`.compiled/universe-<provenance_id[:16]>.msgpack` (`universe/compiler.py:811`). Every consumer
names the level it runs, and the checkpoint records it as `level_name`
(`training/checkpoint_utils.py:418`). This is q35: the level is named at launch (COMPILER.md §8.3).

`check` is the second half: it samples one seeded world of one level and reports actions that
can't be told apart, actions never legal, terminals never fired and dead ends. It reports rather
than refuses, and a clean result is not a proof (COMPILER.md §7).

### 3.2 Identity

Family hashes come from the declaration registry (`universe/families.py`), over resolved values,
not text. Training resume and serving gate on the registered resume families, the VFS identity,
the encoder's token contract, the action count and the world roster. `experiment` and
`evaluation` are recorded, not gates; `config_hash` and `provenance_id` are cache fingerprints
only. Do not count hash fields in a document: read them from `families.py` (COMPILER.md §9).

### 3.3 Why the contract matters

1. **Reproducibility.** A checkpoint is pinned to the world it was trained in, and resume refuses
   on mismatch. The runtime goes further: resume is bitwise exact, with every random stream keyed
   by (seed, world id, episode, site) and held under RNG custody (RUNTIME.md §8). John ruled on
   11 Dec 2026 that resume may re-seed every stream at episode boundaries instead of restoring
   live generator state (RUNTIME.md §8.6), and revised it on 13 Dec 2026 (q34): live mid-episode
   RNG custody stays, because it works, alongside episode-boundary re-seeding of effect streams
   (`effects/streams.py:26-45`, 00f971ec). The 11 Dec ruling meant "nice to have, but other
   priorities", not removing working code.
2. **Transfer across levels.** The observation is a set of typed tokens with a fixed payload
   width per type and a per-level capacity. `token_type_schema_hash` is the transfer contract and
   is equal across every compilable shipped level; the flat width and `layout_hash` belong to
   each level (VFS.md §5). Weight transfer exists but is reachable only from tests (BAC.md §2.10).
3. **Leaving Hamlet.** The same token and action contract is what an outside game must produce to
   run a Hamlet-trained network. There is no export path yet (EXPORT.md).

> **No dimension literals.** Ask the compiled artifact:
>
> ```python
> spec = universe.get_level("L1_full_observability").token_spec
> spec.total_dims      # width of the flat view
> spec.census          # {token type: count}
> spec.row_layout()    # (type, slot, start, end) per row; presence leads each row
> ```

---

## 4. Honest status

[README](../../README.md#project-status) is the canonical status. The architectural shape:

**Built.** A YAML pack compiles to a frozen, hash-carrying artifact that drives N vectorised
single-agent worlds on torch. Variables live in one store (#114) and meters are bounded variables
(#119). *Landed since (#121):* meters are variables and nothing more: the `bars` family and the
`meter` token are deleted, depletion, recovery and cascades are authored transition rules, and a
lethal bound is an authored failure terminal. Affordance prices, hours and action costs are
authored expressions (`requires`, `available_when`, leading commands). General `rules` with
named phases (#91), terminals as the only fact about how an episode ends, and rewards as declared terms with potential shaping (#81) are built. The brain declares
encoder, memory and head (eight combinations); the learner declares DQN or Double DQN, optimizer,
loss, replay and cadence. Resume is exact under RNG custody. Training telemetry, evaluation per
drive term, recording and a replay viewer landed in #116 and #120.

**Built but unexercised.** The demonstration pack uses none of effects, items or multi-tick
affordances (UAC.md §5.4, §6.3). *Landed since (#121):* it is now written in the general
language: its meters move by authored rules (`configs/default_curriculum/rules.yaml`), its
episodes end on authored terminals (`terminals.yaml`), and `L3_temporal_mechanics` gates hours
through `available_when`. Bitwise-equal traces across landings still prove nothing about effects
and items, which no shipped demonstration level touches.

**Parses but inert.** Five normalisation kinds that never compile, `clamp` and
`last_write_wins` behaving as `overwrite`, item `tags`, a zero effect budget, and labels with no
emitter (COMPILER.md §12.2; VFS.md §1). The rule (q25) is that an accepted option nothing
consumes is refused or cut. *Landed since (#125):* `for_each … as:` is deleted,
`for_each: active_effects` is refused at compile, and `max_active_effects` is capped at 64 per
scope (`universe/validation/limits.py:27`).

**Embodied assumptions still in code.** Position is substrate state, not an agent variable;
access control knows only `engine` and `agent`; a multi-tick affordance needs the day clock
switched on; the curriculum clock and adaptive curiosity read survival time, not the declared
outcome (UAC.md §8; EXPERIMENTS.md §2). *Landed since (#121):* costs on meters only and the
24-tick opening hours are gone; a price is a `requires` conjunct and a command on any variable
(q26), and hours are an `available_when` conjunct.

**Pending.** ~~The token-schema hash move, one artifact per pack (#19) and the learning check
(#8).~~ *Landed since:* the token-schema hash move in #121 (meter token into `variable_element`,
lethal lanes deleted, a `structure` token, opening hours into `available_when`, the affordance
command summary cut, token identity v3; UAC.md §9), one artifact per pack in #124, and the
learning check in #125 (`scripts/learning_check/`; results in README "Learning check"):
`L0_0_minimal` beats a uniform-random and a wait-only policy, `L0_5_dual_resource` and
`L1_full_observability` tie the wait-only policy, and the Low Energy Delirium contrast is
untested. Its evaluation reuses the training roster and scores extrinsic return, so it is neither
held out (q56) nor scored on a declared measure (q19). In 0.2.1 the
[evaluator](../config-schemas/evaluation.md#episode-results) reports each world's winning
terminal and outcome. Held-out evaluation and the item join fix (q53a, below) remain pending
before step B.

> **John's ruling (11 Dec 2026, after the Gemini review triage):** three things land **before**
> step B: the token type schema change (UAC.md §9) carrying a join key that ties each agent's and
> item's state rows to its own token (VFS.md §9.2), so the schema moves once; the evaluator fixes
> (each report names the terminal that fired and its outcome, and evaluation worlds no longer
> follow the training roster, RUNTIME.md §10); and the learning check (#8) against random and
> constant baselines. Step B follows them; step A follows step B. The first cut of step B ships a shared network only, with separate networks per agent
> next (AGENTS.md §5).

**Landed against a ruling (the ruling stands; the code is to be undone, ruled 13 Dec 2026).**
*Not built yet* as ruled, at main 00f971ec:

- q27: general filtered reductions `*_over(group, var, where:, empty:)`. Main has unfiltered
  `sum_agents`, `min_agents`, `max_agents`, `mean_agents`, `any_agents` and `all_agents`
  (`world/expression/functions.py:2092-2150`, landed 13 Dec in #123), to be replaced.
- q30: one `structure` token per blocked region, with a declared cap. Main publishes one slot per
  blocked cell with no cap (`environment/token_publishers.py:528-545`, #121).
- q32: `time_in_window` takes its period from `day_length`. Main takes it as a fourth argument,
  `time_in_window(time, start, end, period)` (`world/expression/functions.py:2408-2420`).
- q58: the training roster may be derived as `w0..wN-1`, shown by `inspect` and kept in the run.
  Main requires a separate `--world-roster` JSON file (`scripts/run_demo.py:56-61`).
- q53a (ruled 13 Dec, option a): the item token gets its own slot field beside the holder's
  slot, so an item's `variable_element` rows join to its token. Main's item token carries only the
  holder's inventory slot (-1 on the ground, `environment/token_publishers.py:322`), while the rows
  carry the item's own slot (`universe/dto/token_spec.py:1185-1190`). Not built.

**Target, not built.** Several agents per world; several brains with scoping and pairings;
filtered cross-agent reductions (`*_over`, q27); held-out evaluation world sets (q56; evaluation
today takes the checkpoint's training roster, `demo/policy_evaluation.py:109-114`, 00f971ec);
declared measures and experiment comparison; settings tiers and starters; templates; CAC; the
brain's filter pipeline (perceive, remember, evaluate, filter, act); model export; evolutionary primitives (an evolution set after per-brain learners, q21; outside
CAC, q50).

---

## 5. Document map

The architecture set is the fifteen documents in `docs/architecture/`. OPEN_QUESTIONS.md and
CHANGES.md are its decisions log: every ruling by number, and what each ruling changed.

| Document | Covers |
| --- | --- |
| HLD.md (this) | purpose, users, design rules, the pillars, the artifact contract, status |
| STRATA.md | space: substrate families, the 0-D stratum, topology, the action and observation seams, position, time |
| UAC.md | world rules: variables, meters, rules, affordances, terminals, drive, effects, items, `check` |
| VFS.md | the ABI: variables, scopes, access control, tokens, VTC, expressions; groups, reductions and access with several brains (target) |
| BAC.md | the brain and learner today; the filter pipeline and brains as bindable units (target) |
| COMPILER.md | the nine stages, diagnostics, `check` vs `compile`, cache and provenance, no hidden defaults, templates (target) |
| CAC.md | Curriculum as Code, the sixth pillar: drift plans, limits, stage checking (target) |
| AGENTS.md | the agent model and brain binding |
| EXPERIMENTS.md | measures, done, comparison, tiers, starters, evolution |
| PRIMITIVES.md | primitives and the template library |
| RUNTIME.md | how a run executes; custody and resume |
| EXPORT.md | taking a model out of Hamlet |
| REFERENCE_EXPERIMENTS.md | the three yardstick experiments, to become packs compiled in CI (q22) |
| OPEN_QUESTIONS.md | decisions log: every question put to John, numbered q1 to q66, with his ruling |
| CHANGES.md | decisions log: what each ruling changed in this set, and what was noticed outside it |

Supporting, authoritative in their lanes:

- `docs/config-schemas/`: one field-level reference per authoring family. Trust a page unless it
  opens with its own staleness banner.
- `README.md`: what ships.
- `docs/vision.md`: product framing.
- `CONTRIBUTING.md`: the design rules a contributor needs ("Worlds are independent", which is
  the S1 rule; one spelling per reference; no domain knowledge in the engine), persisted formats
  and hashes, and the local gate. It took over these from `docs/remediation/`, deleted in #125.

## 6. Open questions for John raised at this level

1. **Decided 12 Dec 2026 (John accepted the lean): the documents stand without the `internal/` audits; they are not brought into the repo.** (CHANGES.md q37) Was: The status chain: should the `internal/` audits these documents used to cite come into the
   repo, or should the documents stand without them (this revision assumes the latter)?
2. ~~Step A or step B first?~~ Decided 11 Dec 2026: several agents per world first. The
   questions that now come first are listed in AGENTS.md §5.1.
3. ~~Is bitwise-exact resume a fixed requirement?~~ Decided 11 Dec 2026: re-seed at episode
   boundaries (RUNTIME.md §8.6). Revised 13 Dec 2026 (q34): live mid-episode RNG custody stays,
   alongside episode-boundary re-seeding of effect streams.
4. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): the three reference experiments become packs compiled in CI, as the remediation's yardstick, and an A-against-B pair is added.** (CHANGES.md q22) Was: Should the three reference experiments become packs compiled in CI (REFERENCE_EXPERIMENTS.md)?

Each document collects its own open questions at its end; CHANGES.md lists them all.
