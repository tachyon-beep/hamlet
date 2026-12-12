# Universe as Code (UAC)

Document date: 2026-08-24
Status: **Current** (reviewed 2026-08-24) — part of the six-document HLD set.

Supersedes the archived UAC v2.5 document (2025-11-03) wholesale — the old text described
`cascade_engine`, `affordance_engine`, `reward_model`, ageing/retirement and a money convention
that no longer exist (or never shipped). Git history and `internal/docs/architecture-archive/` preserve it.

This guide is deliberately thin: it defines what UAC *is*, maps the old vocabulary onto the
current subsystems, states the current pack convention and the decided direction for it, and
routes to the authoritative reference docs. **It does not duplicate schemas.** Where this
document and a reference doc disagree, the reference doc — and above it, the source — wins.

`docs/config-schemas/` is the live reference tier. The 2026-08-24 recut (commit `c4e8bd58`)
swept it into the archive; it was restored on 2026-08-26 and is maintained. Trust a file there
unless it opens with its own staleness banner. Today `effects.md`, `enabled_actions.md` and
`items.md` carry one. (Corrected 2026-10-31: this note used to call the
whole directory archived and unmaintained.)

---

## 1. What UAC is now

The compiled target has three major declarative subsystems:

| subsystem | question it answers | authored in | authoritative doc |
| --- | --- | --- | --- |
| **Strata** | *Where can things be?* — substrate type, topology, boundaries, distance metric, position encoding | `stratum.yaml` and level `arena.yaml` | `STRATA.md`; `src/townlet/config/stratum_config.py` |
| **UAC — Universe as Code** | *What exists, and how does it change?* — variables, observations, items, effects, affordances, actions, transitions, rewards, terminal conditions | everything else in the pack (§3) | this doc as router; `VFS.md`; `docs/config-schemas/` |
| **BAC — Brain as Code** | *How do agents think?* — network architecture, optimizer, loss; and as target state, behaviour contract and think-loop graph | `brain.yaml` | `BAC.md` |

Historically (v2.5) "Universe as Code" meant *strata + world config* as one blob. Strata is now
promoted out as its own subsystem — space is a different kind of declaration from world rules,
compiled against a different DTO — and UAC is the name for the third pillar: **the world-rules
layer**. All three compile through the Universe Compiler
(`src/townlet/universe/compiler.py`, seven stages — see `COMPILER.md`) into one frozen,
hash-carrying `CompiledUniverse`.

**UAC's ABI is VFS.** The Variable & Feature System is the typed state / observation /
transition contract that everything in UAC compiles down to: meters are variables, observations
are typed tokens over exposed state (no activity mask; that framing died at the 2026-08-26
token cut), effects and affordances read and write variables,
transitions are VTC programs over variables, rewards (DAC) read variables. There is no second
ontology underneath. In that precise sense the old standalone "universe spec" is subsumed: UAC
is the *authoring* layer, VFS is its *type system and runtime*, and this guide is closer to a
recipe book over VFS than to an independent specification. See `VFS.md`.

---

## 2. The contract: why "compiled" matters

A pack compiles to a `CompiledUniverse` carrying provenance hashes. The full declared-vs-enforced
picture is in `HLD.md` §5.2. Which family hashes a checkpoint stamps, and which of them gate
resume, is declared once in `universe/families.py` (`checkpoint_fields` and each family's role);
do not count them here. From UAC's side, the two that
matter most are `vfs_hash` (variables + observation + actions + transition graph) and
`drive_hash` (DAC); both are enforced.

What that buys:

- **Reproducibility** — the artifact pins exactly which world a checkpoint was trained in;
  resume refuses on hash mismatch, including across levels of the same pack.
- **Transfer** — rides on the token type schema (`token_type_schema_hash`), which is the
  same across universes, and on the pack's single global action vocabulary. The observation
  width (`TokenSpec.total_dims`) is per universe; there is no superset or activity mask
  (corrected 2026-10-31).
- **Deployment (target, not built)** — a trained policy is portable to any host that publishes
  the same declared telemetry (variables, bounds, normalization) and accepts the same action
  vocabulary at the same cadence. Fidelity lives *below* the interface. The export path itself
  is not yet built (`hamlet-0cdb8a6d1a`).

Never quote observation-dimension literals in docs — ask the compiled artifact
(`token_spec.total_dims`, `token_spec.census`, `token_spec.row_layout()`). See `HLD.md` §5.3.

---

## 3. Pack anatomy — the current convention

**Files are transport (declaration-store Cut A and Cut B, 2026-10-01; corrected here
2026-10-31).** The compiler discovers every `.yaml`/`.yml` document in the pack (subfolders
included, `.compiled` excluded) and identifies each one by its content, not its filename
(`townlet.universe.declarations.DeclarationStore`; full rules in
`docs/config-schemas/declarations.md`). A file's place decides only its scope: anything under
`levels/<level>/` is level scope, everything else is pack scope. The filenames below are the
shipped convention, not a manifest. `loaders/preflight.py` checks only that the pack directory
exists. It no longer lists required or forbidden files.

Pack-level declarations plus per-level declarations, **not** flat `configs/<level>/`. Shown with
the conventional filenames that `configs/default_curriculum` uses:

```
configs/<pack>/
├── experiment.yaml         # experiment:  pack identity / metadata              (required)
├── stratum.yaml            # stratum:     substrate family, rank, metric and movement       (required)
├── environment.yaml        # environment: affordance registry                   (required)
├── variables.yaml          # variables:   the one registry-variable roster (meters
│                           #              included) and item_profiles           (required)
├── actions.yaml            # actions:     global action vocabulary              (required)
├── brain.yaml              # bare brain:  network / optimizer / loss            (required)
├── items.yaml              # items:       item catalog                          (optional)
├── effects.yaml            # bare effect_definitions                            (optional)
├── rules.yaml              # rules:       transition rules, a level may replace  (optional)
└── levels/<level>/
    ├── arena.yaml          # arena:       extent and boundaries (spatial levels only)
    ├── terminals.yaml      # terminals:   success and failure conditions        (optional)
    ├── affordances.yaml    # affordances: interactable world actions
    ├── drive.yaml          # drive:       DAC reward specification
    ├── learner.yaml        # learner:     algorithm, optimization, update and replay
    ├── run.yaml            # run:         run identity and output envelope
    ├── evaluation.yaml     # evaluation:  held-out protocol
    └── curriculum.yaml     # curriculum:  vision + temporal switches
```

Constraints worth stating because they are easy to get wrong:

- **Required means a required declaration, not a required file.** The required pack families
  are `experiment`, `stratum`, `environment`, `actions`, `brain` and `variables`. Every level
  requires `curriculum`, `affordances`, `drive`, `learner`, `run` and `evaluation`; `rules`,
  `terminals` and `items_appearance` are optional. Every level family but `run` may be declared
  once at pack scope instead. Spatial levels require `arena`, which aspatial levels refuse.
  A missing one, a duplicate
  one (with both `file:line` origins), or an unknown shape is a compile error.
- **Scope is enforced.** A pack-only family found under `levels/<level>/` (for example
  `variables`, `stratum`, `effects` or `items`) is refused with `DECLARATION_SCOPE`. The only
  level-scope optional families are a complete brain override and an item-appearance list.
- **Variables are declared once.** The single `variables:` declaration replaces the deleted
  `vfs_profiles.yaml` and `variables_reference.yaml` languages and the old variables in
  `environment.yaml` (Cut B). Its contract is `docs/config-schemas/variables.md`. An old
  payload fails at compile. There is no filename reader, alias or translation.
- There is **no** `configs/global_actions.yaml` and **no** file named `drive_as_code.yaml` in any
  shipped pack. Both paths appear in archived docs; a grep for either returns zero hits and will
  falsely "confirm" whatever you were checking.

Schemas for each declaration: `docs/config-schemas/`. Do not restate them here.

---

## 4. Files are transport; declarations are the unit

The compiler discovers declarations recursively by wrapper key. Filenames and subfolders
are conventions, but pack and level scope determine which declarations are valid.
For example, each level requires a `drive:` declaration, not a file named `drive.yaml`.

The family registry defines which declarations can merge. Catalog fragments merge in
sorted pack-relative path and document order, keeping each list's authored order.
Duplicate declarations name both source locations rather than silently shadowing one.

See [declaration discovery](../config-schemas/declarations.md) for the family table,
scope rules and examples.

---

## 5. Concept map: v2.5 vocabulary → current subsystem

| v2.5 chapter said | where it actually lives now | reference |
| --- | --- | --- |
| meters/bars, depletion, "physics are data" | VFS variables + authored `rules` (depletion and cascades) + `VTCBoundsClampProgram` | `docs/config-schemas/variables.md`, `docs/config-schemas/rules.md`, `VFS.md` §11–13 |
| `cascades.yaml`, cross-meter dynamics, modulations | Authored `rules` (dynamics, cascades, costs of acting); a scaling is a `let` in the affordance's commands | `VFS.md` §14, `docs/config-schemas/affordances.md` |
| terminal conditions, end-of-life | Level `CompiledTerminals` after expression evaluation, in authored order; a lethal bound is an authored failure terminal. A drive's `kind: terminal` terms pay the winner; its `kind: potential` terms pay `−Φ(s)` on any ending. | [Terminals](../config-schemas/terminals.md), [Drive](../config-schemas/drive.md) |
| affordances, costs, effects, multi-tick | `affordances.yaml` (a price is a `requires` conjunct and a command) + VTC action writes, occupancy, interaction progress | `docs/config-schemas/affordances.md`, `docs/config-schemas/effects.md` (the latter carries a staleness banner) |
| `reward_model`, episodic scoring | **deleted** → DAC (`drive.yaml`: authored terms lowered to a checked reward program, `drive_hash`) | `docs/config-schemas/drive.md` |
| observability levels | compiled `TokenSpec`: declared exposure + normalization; `active_vision: partial` zeroes out-of-range spatial tokens without changing the width | `VFS.md` §8, `docs/config-schemas/variables.md` (current Cut B contract) |
| time of day, action masks | `curriculum.yaml` enables actions and the clock. An enabled custom action also needs its world-local `actions.yaml` `when` to hold. INTERACT reads the affordance's `available_when`, where opening hours are a `time_in_window` conjunct. | `docs/config-schemas/enabled_actions.md` (carries a staleness banner), `docs/config-schemas/affordances.md` |
| grid, positions | **Strata** (promoted out of UAC) | `STRATA.md`; `archive/substrate-system.md` for history |
| money ≈ $100 at 1.0, clamped | **dead** — the `[0,1]` clamps were removed in WS-1(e); money is a bounded variable like any other | `docs/config-schemas/variables.md` |
| ageing, retirement, Bed/Job/Hospital/Bar set | never shipped; the shipped demonstration pack is `configs/default_curriculum` (14 affordances) | `CLAUDE.md` "State Representation" |
| expression snippets in YAML | the closed, typed expression language | `docs/config-schemas/expressions.md` |

Two v2.5 principles survive unchanged and remain the point: **physics are data; values are
data.** The no-defaults principle (`extra="forbid"`, no hidden behavioral defaults) and the
rule against branching on a variable's name enforce both principles.

### DAC is a UAC surface

Drive as Code is not a fourth subsystem. A level's reward is authored in its `drive` declaration
as two ordered lists of terms, `extrinsic` and `shaping`, plus an intrinsic curiosity strategy.
A term is an expression pair, a bool `when` and a numeric `value`, with a `kind`: `step` pays on
every live transition that no terminal ended, `terminal` pays on the transition its named
authored terminal wins. A shaping term may instead be a `potential`, a numeric Φ with no `when`,
which pays `γ·Φ(s′) − Φ(s)` on every live transition, with `Φ(s′) = 0` on any ending (a lowered
lethal included) and γ bound at compile from the level learner's `learner.algorithm.gamma`. The Universe Compiler checks each term in the drive read context at its
authored line and lowers the drive to the level's `reward_program`
(`src/townlet/universe/compilers/rewards.py`), which is evaluated once at the step's reward point
over the successor state. It reads VFS variables like everything else in UAC, and carries its own
enforced `drive_hash`. The `RewardStrategy` classes, `training.yaml: reward_strategy`, and later
the drive's own menu of strategy and shaping types, modifiers and `terminal_rewards`, were each
deleted outright, not dual-pathed.

```
delivered = extrinsic + intrinsic + shaping
intrinsic = novelty × runtime intrinsic scale × base_weight × weight
```

`weight` is an authored expression; a crisis suppression is `where(energy >= 0.2, 1.0, 0.0)`.
Schema, read rules, refusals and the recipes that replace the old types:
`docs/config-schemas/drive.md`.

---

## 6. Honest status — where the doors are missing

UAC's mechanics are substantially built and verified; the gaps cluster at authoring doors. The
full line-level audit is
`internal/docs/architecture-archive/REVIEW-2026-08-24-vfs-implementation-vs-spec.md`; its **Headline** and
**Top gaps** sections are the source of truth. Read them rather than a restatement. The headline
shape: *the mechanics are built; the doors are missing.*

Summarised only far enough to route:

- **Access control / hidden state has no authoring surface.** `readable_by` / `writable_by` are
  compiler-hardcoded on both required surfaces, `exposed_to` fails open (omitted *and* explicitly
  `[]` both rewrite to `["agent"]`), and the observation path bypasses the checked accessor.
  Privacy mechanics are unauthorable today while appearing authorable — one systemic gap wearing
  about six ticket numbers. *(Superseded: every variable in the one `variables` declaration now
  declares `readable_by`, `writable_by` and `exposed_to`; the registry checks them and the
  `variable_element` publisher reads through `authorize_read`. See `VFS.md` §6.)*
- **`variables_reference.yaml` variables never reached the compiler symbol table** — the
  pair / affordance / zone / group / message scopes allocate storage that no effect, affordance
  or drive can reference (`hamlet-33e520cebd`). Five of nine scopes are unreachable declaratively. *(Superseded 2026-10-31: `variables_reference.yaml` is deleted (Cut B) and every declared variable enters the symbol table; zone, group, pair, message and agent_private are deleted; the scopes are global, agent, item and affordance.)*
- **`lifetime` is hardcoded** on both required surfaces (environment.yaml → always `tick`;
  profiles → `persistent` / `episode`), so no author-declared counters or accumulators exist.
  *(Superseded: every variable declares `lifetime` (`tick`, `episode` or `persistent`) in the
  `variables` declaration; see `docs/config-schemas/variables.md`.)*
- A handful of **compile-green / crash-at-step-1 seams**: VTC modulation `condition:`, three of
  the transition-rule write composition modes, zero-affordance packs, and `num_agents`-shaped global
  tensors. These violate the project's own fail-loud-at-compile discipline. *(Partly superseded:
  the modulation surface is deleted; a scaling is a `let`. The two occupancy
  claims on a transition-rule write fail at parse, and the rest compile and run. See `VFS.md`
  §14.4 and §16.3.)*

The first three gaps came from splitting variables across multiple authoring surfaces. The
compiler now reads one canonical [variables declaration](../config-schemas/variables.md).

**When extending this guide with recipes, only add recipes that compile *and run* against the
shipped engine.** A recipe that demonstrates an open gap belongs in the audit doc or the tracker,
not here.

### Future direction: declared propagation (proposed 2026-08-24 — not designed, not built)

**Everything in this sub-section is proposal — zero implementation exists.** The owner proposes
making observability itself a UAC/VFS declaration: **observation gates** — a declared
per-(observer, source) predicate that masks what reaches an agent's observation. Example shape:
vision range defined as an expression over a `brightness` variable on a continuous plane,
latched to zero everywhere except the observer's current floor. Under that model, today's fixed
`vision_range` / POMDP window becomes one special case of a declared propagation function.
Honestly placed: this is the *dynamic* counterpart of the static epistemic-access surface
(`exposed_to` / `readable_by`), which today has its own open gaps (§6 above — the 2026-08-24
VFS audit's systemic finding). Token observations, with their per-token presence bits, are the
natural carrier, so any design here follows the token migration rather than preceding it.

---

## 7. Reference index

- **Compiler**: `COMPILER.md`; CLI `python -m townlet.universe {compile,inspect,validate,check}`.
  `check --level L --ticks N --seed S` steps one seeded world with random legal actions and
  branches every legal action at each sampled state. It reports groups of actions that always
  produced identical successors, actions never legal, terminals never fired and states with no
  legal action, plus advisory reports on rules, variables, `requires`, observation ranges and
  structure tokens; it exits 1 on an identical group or a dead end
  ([declarations](../config-schemas/declarations.md#checking-pack-behavior)).
- **VFS (the ABI)**: `VFS.md`; implementation map in
  `archive/vfs-current-implementation.md` (accurate per the 2026-08-24 audit on everything
  checked **except** its access-control and `agent_private` claims — see §6)
- **Strata**: `STRATA.md`; history in `archive/substrate-system.md`
- **Brain**: `BAC.md`, `docs/config-schemas/brain.md`
- **Schemas** (one per declaration family): `docs/config-schemas/` — the live reference
  tier (restored 2026-08-26; `effects.md`, `enabled_actions.md` and `items.md` open with
  staleness banners) — affordances, brain, declarations, drive, effects, enabled_actions,
  evaluation, expressions, items, learner, presentation, rules, run, terminals, variables
- **Status**: `README.md` — authoritative over this document where they disagree
