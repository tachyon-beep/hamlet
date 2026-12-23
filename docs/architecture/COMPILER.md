# The Universe Compiler

The compiler checks every level in a pack and emits one `CompiledUniverse`.
Training, evaluation, transfer and the viewer select a level from that
artifact. Each consumer checks the contract relevant to its operation.
A reusable [local cache](#82-cache) and a [published experiment](#sharing-an-experiment)
answer different questions.

This chapter describes the current compiler and marks what is not built.
The [later amendments](DECISIONS.md#later-amendments) hold the decisions
behind it. Follow the linked source and
current configuration references for implementation details.

- **Source:** `src/townlet/universe/` (`compiler.py`, `families.py`, `declarations.py`,
  `parsed_pack.py`, `stages.py`, `errors.py`, `error_codes.py`, `source_map.py`,
  `symbol_table.py`, `compilers/`, `validation/`, `loaders/`, `dto/`, `behavior_check.py`).
- **Artifact:** `src/townlet/universe/compiled.py` (`CompiledUniverse`).
- **CLI:** `python -m townlet.universe {compile,inspect,validate,check}` (`universe/__main__.py`).
- **Context:** `UAC.md` (what is compiled), `VFS.md` (the ABI it compiles to), `STRATA.md`,
  `BAC.md`, `HLD.md` (what the artifact guarantees), `AGENTS.md` and `EXPERIMENTS.md` (target
  declarations the compiler will need to own). README is the status authority for what ships.

---

## Parsing a pack

[`ParsedPack.from_experiment_dir`](../../src/townlet/universe/parsed_pack.py)
parses each declaration against its schema (stage 1 only) and returns one
`ParsedLevel` per level. It does not run preflight or the limits, semantic and
reference checks. For a fully checked pack, use the
[authoring API](../config-schemas/authoring.md), which returns diagnostics or a
compiled universe. The [affordance declaration](../../src/townlet/config/affordances_config.py)
retains its stored hash tag so changing the Python name preserves resume
and transfer identity.

A pack declares its [groups](../config-schemas/groups.md) once. `ParsedPack.groups`
returns the authored groups. `ParsedPack.variables` and `ParsedPack.items`
are projections of the authored families (§3). Current packs use
[declaration 9.0.0](#81-the-artifact). The [migration tool](../../scripts/migration_0_2_1/README.md)
converts 0.2.0, 0.2.1 and 0.3.0 packs, and the [changelog](../../CHANGELOG.md) lists the format changes.
Compiler and artifact versions have separate numbers.

## Status at a glance

| Capability | Working boundary | Design beyond it |
| --- | --- | --- |
| Declaration discovery and checking | [Families](../../src/townlet/universe/families.py) determine scope, identity, replacement and merge rules. Expressions are checked in their read contexts. | Track expanded declarations back to source and report missing permissions across libraries. |
| Fixed inputs | Concrete family values, a specific [clock reference](../../src/townlet/universe/clocks.py) and [constant proofs](../../src/townlet/world/expression/proofs.py) inside expressions. | [Resolve VFS constants across declarations](#constants-and-level-overrides) before allocation. |
| Planning and tools | Checked expressions, phase plans, shared named calculations, source marks and a pack cache. | The [quality pass](#compiler-quality) carries that information through execution planning, editing and reuse. |
| Whole pack | [One artifact](../../src/townlet/universe/compiler.py) contains every level and its effective brain and learner. | Preserve an inspectable original, editable forks and compatible standalone launch. |
| Execution | One agent per world, named groups, fixed capacity, compiled token layout, actions, [move functions](../config-schemas/movement.md), effects, rules, events, stops and reward delivery. An optional [practice plan](../config-schemas/practice.md) and [candidate](../config-schemas/candidate.md) for one learner. | Compile [participant bindings](AGENTS.md), conflict resolution, teaching inputs and the rest of the [curriculum plan](CAC.md). |
| Author feedback | [Static diagnostics](#6-diagnostics) before training and separate [sampled behaviour](#7-check-versus-compile). | Explain the source and cost of each expansion. Reject behaviour the implementation cannot honour. |

---

## 1. Scope

- **Input:** one config pack: every `.yaml`/`.yml` document under the pack directory, recursively,
  excluding dotfiles and dot directories. Content identifies the declaration family; the path (pack root versus
  `levels/<id>/`) identifies scope. Filenames are transport. Contract:
  `docs/config-schemas/declarations.md`.
- **Output:** an immutable `CompiledUniverse` holding the parsed declarations, each level's
  compiled products (action space, legality, transition schedule with its movement program,
  terminals, reward program, interaction programs, item spawn program, practice plan, candidate
  rule, `TokenSpec`), the shared products (VFS profiles, effect catalog, history requirements)
  and the identity hashes.
- **Consumers:** `VectorizedHamletEnv.from_universe`, the training
  pipeline, checkpoint admission, `scripts/evaluate_policy.py` and the live-inference server.
- **Out of scope:** substrate implementations (`STRATA.md`) and the runtime (`RUNTIME.md`). The
  brain and learner are not compiled into networks here; they are compiled as declarations
  (validated, cross-checked and hashed), and the runtime builds the networks from them (`BAC.md`).

Refuse an invalid declaration at its source. Report predictable consequences
of a valid declaration early, including clipped observations, ambiguous
choices and high storage costs. Reserve claims about a particular seed
and sampled path for `check`. This is the [revised q25](../design/compiler.md#tell-the-author-what-is-known).

---

## 2. The pipeline (built)

[`CompilationStage`](../../src/townlet/universe/stages.py) is the single authority for stage numbering; log
markers and diagnostics cite it. [`UniverseCompiler.compile`](../../src/townlet/universe/compiler.py) runs:

| # | Stage | What it does | Where |
| --- | --- | --- | --- |
| 0 | Preflight | The pack directory exists; discover and classify every declaration (wrapper, scope, duplicates, symlinks); derive the content-addressed cache name; return a fresh cached artifact if there is one | [`validate_config_dir`](../../src/townlet/universe/loaders/preflight.py), [`DeclarationStore.discover`](../../src/townlet/universe/declarations.py), [`cache_artifact_path`](../../src/townlet/universe/compiler.py) |
| 1 | Parse | Validate every declaration against its strict DTO, reporting the whole roster before raising; resolve the level clock-period reference | `parsed_pack.py` (`from_declarations`); `families.py` lowering hooks; `clocks.py` |
| 2 | Limits | Check representation and allocation bounds, including the cost of the declared batch. See [resource estimates](../config-schemas/declarations.md#resource-estimates). | [limits](../../src/townlet/universe/validation/limits.py) |
| 3 | Semantics | Build each level’s substrate. Check vocabularies, deployments, placement, reachability, whether the stratum allows the level’s vision and clock, and evaluation worlds and seeds against the training run. Refuse `movement` without space. Multi-tick work is independent of the day clock. | [semantics](../../src/townlet/universe/validation/semantics.py) |
| 4 | Symbols | Register variables, actions, affordances and items; refuse duplicates | [`build_symbol_table`](../../src/townlet/universe/validation/references.py), [`UniverseSymbolTable`](../../src/townlet/universe/symbol_table.py) |
| 5 | Resolve | Walk cross-declaration references, including practice plans and candidates; type-check expressions in their read contexts (§4); check that replay suits the brain, the learner, the world count and the run length; refuse provable same-tick effect cycles; resolve presentation references; refuse a command that writes a variable the engine may not write; check that every action of a level with space attaches a move function | [`resolve_references`](../../src/townlet/universe/validation/references.py), [`resolve_expressions`](../../src/townlet/universe/compilers/expressions.py), [`validate_resolved_training`](../../src/townlet/universe/validation/semantics.py), [`validate_static_write_targets`](../../src/townlet/universe/validation/static_access.py), [`validate_movement`](../../src/townlet/universe/compilers/movement.py) |
| 6 | Shared | Compile world and group variables into VFS profiles, collect history requirements, compile the functions that write and lower the effect catalog | [`VFSCompiler`](../../src/townlet/universe/compilers/vfs.py), [`pack_programs`](../../src/townlet/universe/compilers/functions.py), [`EffectsCompiler.lower_catalog`](../../src/townlet/universe/compilers/effects.py) |
| 7 | Levels | Derive the group table and build the action space, legality, token spec, VFS hashes, movement program, transition schedule, family hashes, interaction programs, terminals, item spawn program, reward program, practice plan and candidate rule | [`UniverseCompiler._compile_level`](../../src/townlet/universe/compiler.py), [`derive_group_table`](../../src/townlet/universe/dto/group_table.py) |
| 8 | Emit | With caching enabled, rediscover and refuse changed inputs. Build the `CompiledUniverse` and publish any requested cache write atomically. | [Emission](../../src/townlet/universe/compiler.py) |

A cache hit at preflight still requires discovery and validation of
the stored artifact (§8.2). On a rebuild `use_cache` controls the final
rediscovery even when writes are disabled. [`validate` and `check`](../../src/townlet/universe/__main__.py)
and [`compile --no-cache`](../../src/townlet/universe/__main__.py)
describe the inputs captured during discovery. They skip that final
comparison. The shared stage finishes the effect catalog against the
pack’s VFS profiles before any level is lowered. The [stage names](../../src/townlet/universe/stages.py)
also identify where a diagnostic originated.

These are the current stages. Today an [arena axis](../../src/townlet/config/arena_config.py)
needs a concrete integer at parse time. [Substrate construction](../../src/townlet/universe/compiler.py)
precedes expression resolution. Folding a literal inside an expression
at that later stage cannot supply a missing width. The target below
specifies the order of dependencies without assigning new stage numbers.

---

## 3. Declaration authority: `families.py`

[`FAMILIES`](../../src/townlet/universe/families.py) owns the closed vocabulary. Each `Family` declares its wrapper
key, schema, scope (`PACK`, `LEVEL`, `LEVEL_WITH_PACK_DEFAULT`, `PACK_REPLACEABLE_PER_LEVEL`),
whether it is required, its merge policy (singleton or catalog with per-list member identity),
its identity role (`GATES_RESUME`, `RECORDED`, `NONE`) and optional hooks for validation,
lowering or a projected identity. A family schema that does not forbid extra fields refuses to
register (`Family.__post_init__`). Adding a family means registering it here; discovery, merge,
hashing, encoding, decoding and checkpoint stamping all follow from the registry
(`scoped_families`, `artifact_hash_fields`, `encode_families`, `decode_families`,
`checkpoint_fields`).

The family table, with scopes and roles, is in `docs/config-schemas/declarations.md` and is not
repeated here. Three projected identities are worth knowing: the `rules` hash is computed over the
lowered rule program, not the authored text (`_resolved_rule_identity`), the `movement` hash over
the programs that the attached functions run (`_movement_identity`), and the `items` catalog has
no identity when it declares no item arena (the `items` entry of `FAMILIES`).

Discovery visits sorted files and successive YAML documents to capture the
source fingerprint and locations. For each ordered list split across fragments,
[`fragment_order`](../config-schemas/declarations.md#identity-fragments-and-order)
places each nonempty contribution. Lower positions come first. Preserve the
order within each contribution. The compiler resolves member identities,
reports collisions at both sources and rejects missing or tied positions.
The resulting indices drive placement, interaction precedence and action IDs.
The source map links each index back to the original member and its order field.

### 3.1 Group lowering

The loader preserves the declared families for hashing and source locations.
The [group schema](../../src/townlet/config/groups_config.py) derives the
two views that existing VFS and item consumers use.

- `lower_variables` binds agent members, shared affordance columns, world
  variables and item members in that order. The repeated affordance rosters
  must agree in member order and schema. A scalar may have a distinct initial
  value for each group. The loader retains the declaration sites of agent
  and world expressions.
- `lower_items` joins each behaviour in `items.item_types` to a group of
  the same name. Missing or extra names fail compilation. Group capacity
  cannot exceed the pooled arena size. The lowered catalog records collection paths,
  capacities and member types, each group's limit and the chosen projection.

The compiler derives the [group table](../../src/townlet/universe/dto/group_table.py)
from these declarations, the compiled item rosters and the level's affordance
order. The item selector order follows the item groups, independently of the
order in `items.item_types`. See [VFS §9](VFS.md#9-variable-groups-and-instancing)
for the distinction between a row, a catalog entry and an identity key.

---

## 4. Expression checking (built)

The drive and the curiosity weight are checked at stage 7, when
[`lower_drive`](../../src/townlet/universe/compilers/rewards.py) binds them to the level’s stops. Every
other authored expression is checked at stage 5 by
[`resolve_expressions`](../../src/townlet/universe/compilers/expressions.py). Both go through
[`check_expr`](../../src/townlet/world/expression/checked.py) and the
[`TypeChecker`](../../src/townlet/world/expression/type_checker.py):

- **Read contexts.** Each site is checked in the context of the code that will evaluate it:
  global and agent expressions, transition writes and rules, action predicates, terminal
  predicates, spawn predicates, reward terms and potentials, interaction and effect pipelines,
  move functions, practice conditions and candidate rules
  ([`ReadContext`](../../src/townlet/vfs/namespace.py)). A context fixes what may be read: for example a potential may not
  read random draws or this tick's interactions, and a terminal cannot read `item.x`. A practice
  or candidate rule reads only its training record.
- **One spelling per reference.** A bare `x` is a registry variable. Use
  `item.x` in a context that binds an item. A compiled row reference such as
  `medkit.durability[2]` cannot select an instance in an expression. The
  compiler resolves each [collection path](../config-schemas/expressions.md#named-collections)
  against its owner, checks the allowed member groups and validates fixed slots.
- **Types and shapes.** Operand types, vector widths, index ranges, literal ranges (a float
  literal beyond float32 is refused), the boolean type of predicates, and
  [expression rows](../../src/townlet/vfs/vtc.py) (`_write_shape_refusal`) against their target scope.
  Rule and action writes are matched to their targets at stage 7, with the transition schedule.
- **Facts about the pack.** Whether the substrate is aspatial (position functions refused),
  which affordances exist and which are deployed per level.
- **Location.** Each problem is reported at the expression's authored `file:line`, with a code
  (`EXPRESSION-*`, `TERMINAL-PREDICATE`, `LEGALITY-PREDICATE`, `VTC-WRITE-TYPE`, `DRIVE-TERM`,
  and others in `error_codes.py`).

**Limits of that guarantee.** A valid expression row alone cannot prove
the destination has the required storage axes. For [occupancy claims](VFS.md#64-occupancy-claims)
the [operation](../../src/townlet/vfs/vtc.py) (`_apply_affordance_capacity_claim`) needs an additional
slot axis. A scalar affordance member has only world and affordance
axes. The [reference validator](../../src/townlet/vfs/vtc.py) (`REFERENCE_WRITE_COMPOSITIONS`) also
restricts composition. The compiler [proves the slot, payload and count](../../openspec/specs/slot-claims/spec.md)
at the authored write (`_claim_payload_refusal`), on fresh compilation and
on reconstruction. It checks an action that no level enables too, because
an empty action mask cannot make an invalid write valid. Live
availability, selected rows and command results are checked at execution.

For [independent commands](UAC.md#independent-branches), [`parallel_reads`](../../src/townlet/effects/parallel.py)
follows the possible lifecycle calls of every branch to their immediate
reads and mutations, including resource admission, implicit removals and
aliasing. A [refusal](../../openspec/specs/independent-branches/spec.md)
names both conflicting paths. Enqueue inputs are analysed separately from
the command list that will execute on delivery.
[`validate_spawn_cycles`](../../src/townlet/universe/validation/spawn_cycles.py) refuses
[provably unconditional same-tick cycles](../../openspec/specs/command-execution-bounds/spec.md).
Data-dependent paths and fan-out are left to the declared
[execution limits](../config-schemas/effects.md#execution-limits).

**Domain errors are run-time, and per world.** The checker cannot know that `log(x)` will meet a
non-positive `x`. Evaluation is eager: an out-of-domain operation marks only its own world's lane,
and the site raises `ExpressionDomainError` (naming the site and the worlds) only when a marked
value is selected and used in a live world ([source](../../src/townlet/world/expression/domain.py)). A drive term raises
[`NonFiniteRewardError`](../../src/townlet/environment/reward_ledger.py) naming the term. Authors guard with
`where`, `if`, `and` and `or`. Reference: `docs/config-schemas/expressions.md` ("World axis").

Pack expressions must work in every applicable level. The
[expression compiler](../../src/townlet/universe/compilers/expressions.py)
checks each level’s deployed affordances and its available period for
`time_in_window`. An expression can use ordinary `tick` arithmetic with
the [legacy clock switch](DECISIONS.md#clocks-and-dates) off.

---

## 5. Lowering (built)

Read these steps as an account of current execution. Compiling a fixed
setting into a program can still leave the [authoring requirement](PRIMITIVES.md#which-settings-belong-in-vfs)
unmet. For example, the [current interaction compiler](../../src/townlet/vfs/vtc.py)
generates the progress calculation from mode and duration. The author
needs control over what advances progress and when it completes.

Stage 7 lowers each level's declarations into executable, hashable programs
([`UniverseCompiler._compile_level`](../../src/townlet/universe/compiler.py)):

- **Action space and legality.** Use the level’s compiled vocabulary and
  enabled choices. A custom action’s `when` and a target’s `available_when`
  affect the mask. At resolution the first available candidate in authored
  order that passes `requires` receives the attempt. A level with no
  statically possible enabled action fails with `NO_LEGAL_ACTION`.
- **Transition schedule.** Bind action writes, interaction progress,
  ordered rules, bounds and observations to the [transition phases](../config-schemas/variables.md#transition-phases-and-evaluation-order).
  Reject invalid reads, writes and references to undeclared actions.
- **Movement.** Bind one [move function](STRATA.md#61-move-functions) to every action of a level
  with space, including actions that do not move ([`compile_movement`](../../src/townlet/universe/compilers/movement.py)).
  Actions whose functions do the same work share one program. See [`movement`](../config-schemas/movement.md).
- **Events and stops.** Preserve all matching events. Compile the separate
  ordered stop selection. An author can pay for an event without stopping.
- **Rewards.** Resolve `brain.reward` to a drive, bind the learner discount
  where required and lower the [reward program](../../src/townlet/universe/compilers/rewards.py).
  Preserve eligibility, composition and final delivery. The learner
  supplies novelty. Measures independently report what happened.
- **Practice and candidate.** Compile an optional [practice plan](../config-schemas/practice.md)
  to its stages, ordered transitions and replay decisions, and an optional
  [candidate](../config-schemas/candidate.md) to its measure and replacement rule
  ([`lower_practice`, `lower_candidate`](../../src/townlet/universe/compilers/practice.py)).
  [CAC §5](CAC.md#5-the-compiler-checks-every-stage) separates the checks that exist from the planned ones.
- **Interactions and effects.** Affordance and item pipelines lower to command programs
  ([`EffectsCompiler.lower_interactions`](../../src/townlet/universe/compilers/effects.py)). The effect catalog
  lowers once per pack, at stage 6 (`lower_catalog`).
- **Item spawns.** `items_appearance` predicates lower to a spawn program
  ([`compile_item_spawn_conditions`](../../src/townlet/universe/compilers/vfs.py)).
- **Observation.** The level's `TokenSpec` is built with its exposure, capacity and identity
  refusals; the brain's encoder decides whether the slot-identity check applies
  ([`ObservationCompiler.build_token_spec`](../../src/townlet/universe/compilers/observation.py)).

---

## 6. Diagnostics

The [diagnostic registry](../../src/townlet/universe/error_codes.py) gives each code a stable
severity and links selected codes to [repair guidance](../compiler-diagnostics.md).
`CompilationMessage` carries the authored location and, when a correction is unambiguous, a
suggested edit. Discovery indexes locations by family, scope and field so moving a declaration
or splitting a catalog preserves the link to the authored line.

`CompilationError.stage` names the first failing stage. Discovery can include independent
schema failures in the same preflight refusal. If a document cannot be attributed to a
family, a missing declaration it could have supplied becomes a hint. A missing shared
declaration names the affected levels together. The CLI prints `[CODE] file:line - message`
and exits 1 on refusal. The [authoring API](../../src/townlet/universe/authoring.py) returns
the structured messages, including hints, without parsing terminal text.

The [diagnostics amendment](DECISIONS.md#later-amendments) revises the timing in q25. The compiler
can determine clipping, item ambiguity, token census, binding degradation and
storage estimates without sampling. `universe/advisories.py` derives these
from the selected level and its marked declarations. Validation, compilation,
inspection, editor results and trainer preflight share that analysis. A valid
experiment can deliberately produce any of these findings. An exceeded
technical limit still refuses compilation.

Run `python -m townlet.universe check` for sampled behaviour. Each report
names the level, seed and number of sampled ticks. The compiler records the
census on the level. JSON inspection retains `token_advisories` and
`binding_degradations` for tools. The `degraded` lines in level inspection
report `history_only` and `sums_only` (§12.2).

---

## 7. `check` versus `compile`

| | `compile` / `validate` | `check` |
| --- | --- | --- |
| What | Static analysis of the whole pack, every level | One seeded CPU world of one level, sampled for N ticks |
| Refuses or reports | Invalid input fails. A static advisory permits compilation. | After successful compilation and sampling, indistinguishable groups or dead ends give exit 1. Other sample findings are informational. |
| Finds | Parse, type, reference, scope, phase, limit, arena and static-legality errors | Actions whose successors are bitwise identical wherever they are co-legal; actions never legal; authored terminals never fired; dead ends |
| Proof | A refusal is definite | A finding is about the sample; a clean result is not a proof |
| In CI | [Pack discovery and validation](../../scripts/validate_compiler_cli.py) covers levels under `configs/`. | Separate from the pack validation job. |

`check` compiles without the cache, then branches every legal action from the same world state
at each sampled tick, comparing world state, physical reward, termination and truncation
bitwise; no learner runs ([`check`](../../src/townlet/universe/behavior_check.py), called by [`_cmd_check`](../../src/townlet/universe/__main__.py)). Its required arguments are
`--level`, `--ticks` (positive) and `--seed` (nonnegative).

An independent viewer follows the same chosen actions and episode resets once. Its
pre-action state supplies a snapshot for the other legal actions. Each alternative
restores into a separate scratch viewer. This includes the RNG streams, history,
collection entries, attachment state, live effects and delayed work. The checker compares restored states and
checks the chosen trajectory against the independent viewer, including rewards,
fired terminals and episode boundaries. A disagreement stops the check.

For T sampled ticks with A legal actions per tick, this uses at most T × (A + 1)
physical steps. Restoring and comparing each branch still costs time proportional
to its current state. The checker also compares each pair of legal actions.
These snapshots belong to the CPU checker only. They grant no training resume
authority and create no new checkpoint format.

**Proposed structured result.** Return a versioned verdict with stage,
diagnostics, source locations and coverage. Distinguish invalid input,
successful analysis with advisories, completed samples with findings,
incomplete sampling and execution failure. A caller expecting a specific
refusal must match its code. A nonzero exit alone can also mean a
completed sample found a dead end. For joint or continuous choices
record the sampling rule and unexplored alternatives. See [what the
author receives](../design/compiler.md#explain-an-edit-before-launch).

---

## 8. Artifact, cache and provenance (built)

### 8.1 The artifact

[`CompiledUniverse`](../../src/townlet/universe/compiled.py) owns the validated
declarations, shared programs, level products and hashes. `UniverseMetadata`
describes the pack. Each level has its own `brain_hash`. Use `available_levels`
to list names and `level_summary(name)` to read a level’s dimensions.

`get_level(name)` and `all_levels[name]` each return an independent view of the
selected level. Editing a nested setting or binding in that view leaves the
compiled product and future workers unchanged. Edit the declaration and
recompile to change play. `family_hashes_for_level(name)` reads just the
level’s stamps. The artifact reader requires `COMPILED_SCHEMA_VERSION`.
The current versions are declaration schema 9.0.0, compiler
0.3.1 and artifact 1.106. A pack that runs commands must declare its
[execution limits](../config-schemas/effects.md#execution-limits). Recompile from declarations that specify
[world events and stops](../config-schemas/terminals.md),
[brain reward and delivery](../config-schemas/drive.md) and
[measurement selection](../config-schemas/measures.md). Grid packs must
also specify wall disclosure and capacity. Check [expansion costs](../config-schemas/declarations.md#resource-estimates)
for high-dimensional worlds, histories and large action menus.
Check [split list order](../config-schemas/declarations.md#identity-fragments-and-order)
before recompiling.

[`VectorizedHamletEnv.from_universe`](../../src/townlet/environment/vectorized_env.py)
binds one level and its VFS profiles at construction and reuses them across
ticks. Supply `universe` and the keyword arguments `level_name`, `num_agents`,
`device`, `world_roster`, `training_seed` and `lane_world_ids`. Training uses
the [compiled roster](../config-schemas/run.md) of ordered IDs `w0` through
`wN-1` (q58). Viewers can bind explicitly selected world IDs.

### 8.2 Cache

Each pack has one artifact at `<pack>/.compiled/universe-<provenance_id[:16]>.msgpack`.
The compiler checks the full provenance ID before serving a cache hit and removes superseded
`universe-*.msgpack` files after a successful write. An old file that cannot be removed is a warning
that names it, and the compile still succeeds. `inspect PACK` then reads the artifact that matches the
pack. If none does, it asks for a compile.

**Pack fingerprint.** `DeclarationStore.config_hash` computes SHA-256 over the source captured
during discovery. For each file in discovery order it hashes the pack-relative POSIX path
followed by the complete YAML text, including any document separators. Each part is encoded
as UTF-8 and prefixed with its byte length as an eight-byte big-endian integer. Text-mode
reading normalizes CRLF and CR to LF. Fingerprinting requires no second YAML parse.

Moving a file within the pack, reordering keys, or changing comments or spacing changes
`config_hash`, even at the same modification time. This preserves the order used by
presentation and captures changes to declaration origins such as a shifted line or column.
A copy under a different root keeps the same `config_hash`. Family hashes still describe
resolved values (§9).

**Compiler provenance.** `UniverseCompiler._build_cache_fingerprint` computes `provenance_id`
from `config_hash`, the resolved pack root, the compiler version, the digest of all installed
`townlet` Python sources and the versions of Python and its dependencies. Alongside PyTorch,
the compiler tracks PyYAML for declaration parsing, Pydantic and Pydantic Core for validation,
pyparsing for expression trees, NumPy for float32 bounds and storage checks, and MessagePack
for serialization. The artifact records the Git SHA separately in `metadata.compiler_git_sha`.

**Freshness.** `compile` and `inspect` share `UniverseCompiler._snapshot_staleness`. The pack
root, `config_hash` and `provenance_id` must match, and the newest YAML modification time
must be no later than the recorded maximum. The artifact's pack and effective level
declarations must agree with the discovered pack, including mapping order, level replacements,
source marks, fragment positions and fields outside the family hashes. Copying a pack
with its `.compiled/` to another root triggers a rebuild.

[`resolve_launch`](../../src/townlet/config/resolved_launch.py) selects the
level and compiles the same captured declarations. A cache hit must match
that snapshot. If the pack changes while rebuilding, the launcher refuses
the inconsistent input before opening run outputs. Retry against the edited pack.

**Reload and publication.** `CompiledUniverse.load_from_cache` rechecks family hashes
and rebuilds the VFS profiles, effect catalog, action products, reward program,
group table, token spec and transition schedule from the stored declarations.
It compares the stored table, catalog contexts, keys and derived bindings with
the rebuilt products. Checked expression origins must match the stored
pack-relative source map. Direct loading refuses an inconsistent artifact.
When compiling a pack, a load failure or stale artifact causes a rebuild.
With caching enabled, the compiler checks the captured texts, paths, level
names and maximum modification time again before emission. A change stops
publication (`CONFIG_CHANGED`). A complete artifact replaces the old file
atomically. A write failure stops the compile (`CACHE_WRITE_FAILED`).

When inspecting a detached file, `origin_status` is `recorded` if the pack
is missing (`freshness.status: unknown`) or differs (`stale`). Only a fresh
match gives `verified` locations.

<a id="83-per-level-artifacts-and-issue-19-built-124"></a>

### 8.3 One artifact per pack

q35 settles the unit of compilation. Select the level at launch. There
is no primary level. [Inspection](../../src/townlet/universe/inspection.py) (`execution_summary`)
shows the optional pack baseline (`pack_brain_hash`) alongside the
effective `level.brain_hash`. Use the selected level’s interface and
brain for admission. A level can replace the pack brain and
supply its own learner. Unchanged world calculations can in principle
be reused when a brain changes. Check the resulting combination again,
including whether the encoder can distinguish its targets.

[Reuse](../design/compiler.md#what-can-be-reused)
involves several independent questions.

| Question | Evidence |
| --- | --- |
| Did the author supply the same files? | Compare the captured relative paths and text. Include resolved dependencies for an expanded pack. |
| Is the meaning the same? | Compare effective typed declarations, meaningful order, units, access, identities, timing and random draws. Preserve both source maps. |
| Can this installation reuse work? | Check compiler, format and dependency compatibility. The current local cache also checks root and freshness (§8.2). Moving or touching identical source need not change its meaning. |
| Can a run resume, transfer or enter a comparison? | Apply the operation’s own checks (§9). For example, a change to publication can be a deliberate [comparison treatment](EXPERIMENTS.md) while changing the policy input contract. |

### Sharing an experiment

**Decided target.** A compatible installation must be able to inspect
and launch the [complete compiled experiment](../design/compiler.md#what-the-recipient-gets)
without the source directory or template library. Include expanded
declarations and their origins. Keep the published original fixed and
explain changes in a [separate editable fork](../design/compiler.md#what-a-fork-changes).
A relabelled display is a changed publication even when the run can resume.

Part of that path works. The engine [ran both levels of a compiled file](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/compiler-gap-analysis.md#running-without-the-original-pack)
with its source directory moved away. The normal launch still needs a pack
directory. A complete distribution and launch workflow remains a target. [Exporting a brain](EXPORT.md) has different
requirements.

A [new demonstration](../design/compiler.md#a-new-lesson-during-training)
can arrive after compilation. Compile the permitted input, recipient,
objective, capacity and admission conditions first. Check actual evidence
and its history before changing the run. At a permitted boundary preserve
the material, selection, order, draws and operator intervention. Resume
with the same lesson and position. A refusal leaves the prior stage intact.

---

## 9. Identity and hashes

Consider two visible offers, Job followed by Bed, at a seed-42 start.
The [worker checks](../../tests/test_townlet/unit/universe/test_compiled_universe.py)
and [reload checks](../../tests/test_townlet/unit/universe/test_compiled_universe_serialization.py)
exercise the following changes independently.

| Change | Source and compiler identity | Effective identity and result |
| --- | --- | --- |
| Rename Job’s file within the same level and preserve relative order | `config_hash` and `provenance_id` change | Same family and resume hashes, same target bindings. Diagnostics name the new file. |
| Edit `level.active_vision` from `global` to `partial` and set `vision_range: 0.1` | Both change | `level_hash` and resume identity change. In this start both targets leave sight. |
| Launch with [`--run-seed 41`](../config-schemas/run.md#launch-overrides) | Both stay fixed | `run_hash`, resume and world execution identities match a pack authored with seed 41. A later unmodified launch still selects 42. |

Do not count hash fields in a document; they are generated. The sources are:

- **Declaration hashes:** one per family with an identity role, at pack and level scope
  ([`_scope_hashes`, `artifact_hash_fields`](../../src/townlet/universe/families.py)). Hashes are over resolved
  values (checked expression trees, resolved clocks), not text or source locations, so respelling
  an expression that parses identically or moving a file does not move them.
- **VFS and token hashes:** `variable_schema_hash`, `observation_schema_hash`,
  `action_schema_hash`, `transition_graph_hash` and `expression_schema_hash`, combined into
  `vfs_hash`; `token_type_schema_hash` (required for transfer) and `layout_hash` (the flat-network
  contract) ([`UniverseCompiler._compile_level`](../../src/townlet/universe/compiler.py)).
- **Which gate resume:** `checkpoint_fields` and `resume_gate_hash` project the registry's roles
  onto checkpoint stamps ([source](../../src/townlet/universe/families.py)). `practice` and `movement` gate resume.
  `experiment`, `evaluation_worlds`, `evaluation`, `measures` and `candidate` have their own
  recorded identities. `functions` has none: the hash of each declaration that calls or attaches a
  function covers what it does. Episode results
  carry the measure declarations. A reporting-only edit leaves resume compatible.
  The selected `level.progress_measure` and its resolved declaration contribute to
  `level_hash` and gate resume. `presentation` and `action_labels` do not gate resume.
  Their source still matters to the published copy.
  Checkpoint admission itself is
  `HLD.md`'s and `RUNTIME.md`'s subject.

**A44 identity.** The `groups` family gates resume. The artifact stores
`catalog_contexts`. The layout and observation hash inputs retain the literal
names `effect_catalog_context_refs` and `effect_catalog_contexts` for both
effect and item catalogs. Adding an observed item group adds a compact
selector lane. It can change layout and observation hashes without changing
the token payload schema. Changing `item_join` moves `brain_hash` and blocks
[weight transfer](BAC.md#210-transfer) between the two settings.

`config_hash` is a cache fingerprint, not an identity: two packs with identical semantics in
different files have equal family hashes and different `config_hash`.

---

## 10. Usage

Inspecting a level reports arena size, group bindings, selector order,
item join or flat network input width. It also shows the effective brain
alongside its pack declaration, action meanings, interaction and phase
order, each rule write with its priority source, and run limits. The JSON
includes `group_table`, `groups_hash`, `brain`, `actions`, `affordance_order`,
`phase_order`, `rule_writes`, `run` and `diagnostics`. See the
[worked CLI example](../compiler-diagnostics.md#inspect-a-successful-compilation).

```bash
# Compile every level and report errors, writing nothing; one row per level
python -m townlet.universe validate configs/default_curriculum

# Compile and cache (writes .compiled/universe-<provenance_id[:16]>.msgpack); --no-cache always rebuilds
python -m townlet.universe compile configs/default_curriculum

# Summarize an artifact: a pack or the artifact path; one row per level, or one level with --level;
# --format table|json
python -m townlet.universe inspect configs/default_curriculum --level L1_full_observability

# Sample one level's behaviour
python -m townlet.universe check configs/default_curriculum --level L1_full_observability --ticks 32 --seed 7
```

`inspect` applies the freshness rule of §8.2 and prints a `Freshness:` line reading `FRESH`,
`STALE` with its reasons, or `UNKNOWN` when the source pack is gone. A fresh match
sets `origin_status` to `verified`. Otherwise the origins are `recorded` and
describe the saved declarations. The equivalent Python query uses the compiled level.

```python
from pathlib import Path
from townlet.universe.compiler import UniverseCompiler

universe = UniverseCompiler().compile(Path("configs/default_curriculum"))
level = universe.get_level("L1_full_observability")
level.token_spec.total_dims       # compact observation width
level.token_spec.flat_input_dims  # width after expanding any item selector
level.group_table.arena_rows      # pooled item rows per world
level.group_table.catalog("item") # selector entries in order
```

Tests: `tests/test_townlet/unit/universe/`. Running them needs the project's environment
(`uv sync`).

---

## 11. No hidden defaults, and the three settings tiers

### 11.1 How "no hidden defaults" is enforced today

The compiler rejects unknown keys and validates each declaration. Actions require a binding
and writes, items require lifetimes, interaction lists and appearance choices,
and stored variables declare `expression: null`. [Rules](../config-schemas/rules.md)
require priority, phase and label choices. A null value explicitly selects the
documented derivation. Effect commands require all fields of the selected kind
and reject fields belonging to another kind.

[Source lint](../../scripts/README-no-defaults-lint.md) checks common default
patterns throughout `src/townlet`. Each exception in `.defaults-whitelist.txt`
names a field or function and a rule. `.defaults-ratchet` counts actual matches,
including repeated calls in a function. CI checks the exact count.

The lint cannot see every Python default. Plain assignments such as `x: T | None = None`
and positional `Field(None)` do not use a `default=` keyword. Omission tests
therefore exercise the declaration models and the compiler directly. The broader q18 work to verify the source tier of every value and report it
in `inspect` remains open.

### 11.2 The three tiers

Assign tiers to **fields** (q15). World definitions include terminals
and the drive term list. User settings include measures and the weights
that a declared [curriculum](CAC.md) may vary under q55. An operator
setting can live outside the pack provided the run records its effective
value. A tier describes editing authority. The [registry](../../src/townlet/universe/families.py)
separately determines scope and which identities each family affects.
For example, a measure selected for progress can affect resume (§9).
Keeping the drive term list fixed during training still allows an
operator to compare two separately compiled reward treatments on the
same physical problem. Trace the dependencies of a [lesson input](CAC.md#two-tasks-in-one-run)
through expansion and expressions. It may change the availability of a
declared counter. It cannot redefine the action that uses it.

**Built (q46, q62).** The compiler requires one `level:` declaration per level.
Its `active_vision`, `vision_range`, `active_temporal` and `day_length` are defines. The
registry hashes the authored payload as `level_hash` for resume. An authored clock link
stays in the artifact and `universe/clocks.py` resolves it against the variable declaration
both at parse and on load. The resolved `LevelConfig` is available through
`CompiledUniverse.get_level(name).settings`. See [level settings](../config-schemas/declarations.md#level-settings).

Those clock fields describe the current format. See the [VFS clock
decision](DECISIONS.md#clocks-and-dates) for the intended replacement.

---

## 12. Target design

### 12.1 One compiler for world and brain (target, partly built)

The compiler validates, hashes and checks the effective brain and learner
for resume. `brain` is a pack declaration replaceable per level. `learner`
is a level declaration that may inherit a pack default. The compiler already
reasons across them. The encoder decides the token slot-identity check
([`binding_findings`](../../src/townlet/universe/compilers/observation.py)). Stage 5 cross-checks learner replay,
brain memory, run horizon and world count
([`validate_resolved_training`](../../src/townlet/universe/validation/semantics.py): `REPLAY_KIND_INCOMPATIBLE`,
`FLAT_REPLAY_CAPACITY_BELOW_POPULATION`, `FLAT_REPLAY_UNTRAINABLE`,
`RECURRENT_REPLAY_UNTRAINABLE`). Stage 3 refuses an evaluation seed equal to the training seed
(`validate_evaluation_inputs` in the same file: `EVALUATION_TRAINING_SEED_COLLISION`).

Not built, and needed by `AGENTS.md`'s agent model:

- **Several agents per world.** A44 requires one agent group with capacity 1.
  A45 adds the agent axis needed for greater capacity.
- **Brain binding and scoping:** a brain bound to all, half, one or a random set of agents, so
  several brains can compete in one run.
- **Explicit agent/brain pairings** the user nominates.
- **Declared action filters** for the brain pipeline (perceive, remember, evaluate, filter, act),
  per vision.md and `BAC.md`.

> **Proposal (not decided):** Pairings and scopes are a family of their own, compiled and hashed
> like any other, so that two runs differing only in which brain drives which agents have
> different identities and can be compared. A random scope names its seed and whether it is drawn
> once per run or per episode, and the draw is recorded in the artifact or the run.

**Random draws** ([q2](DECISIONS.md#q2), 12 December 2026). The author must choose `per_run` or
`per_episode`, and the draw is seeded and recorded either way. Both modes are targets. The
compiler needs the choice to know which one to hash.

**Rewards** ([q3](DECISIONS.md#q3), 12 December 2026). Each agent's reward is computed from its own
row, with team terms only where declared. With several brains the compiler would lower one reward
program per brain scope rather than one per level.

### 12.2 Refusing what parses but cannot run (target, partly built)

q25 requires every accepted behavioural setting to have an observable
consumer. Refuse obsolete forms at their source. For example, prices
belong in requirements and commands. The former `opening_hours` key is
replaced by an availability predicate.

Five [normalisation kinds](VFS.md#52-normalisation) reach the parser
but fail at exposure, their only permitted use. A [direct Q head](BAC.md#22-brain-slots)
is a different case. It compiles with three required settings which
[inspection](../../src/townlet/universe/inspection.py) reports as
`identity_only`. Keep their effect on compatibility visible for this
revision.

**[Approved for the next head schema](DECISIONS.md#later-learning-choices).**
Resolve the effective `q` head before checking its fields. With
`hidden: []`, reject `activation`, `layer_norm` and `dropout` at their
source even for a zero or false value. With hidden layers, require
all three independently of the encoder under q57. The same checks
apply after constant resolution and library expansion. Preserve the
separate `dueling_q` contract.

Version the declaration and affected persisted formats with the change.
Update packs and references together. Recompute the effective brain
and any pack baseline hashes and check dependent resume and transfer
identities. An old direct head must receive a diagnostic identifying
the fields to remove. Never silently drop them on load.

**Effect capacity.** The old ceiling of 64 per scope is gone.
[`max_active_effects`](../config-schemas/effects.md#max_active_effects-mapping-required-for-a-nonempty-catalog)
is a budget per target, shared by effect IDs including hidden effects.
A positive budget of two on ten item rows reserves twenty slots.
A spawn into a zero budget fails compilation. More than 64 reserved
slots per world raises an advisory. Exceeding a technical storage
limit still fails. At runtime a full target refuses an additional
instance. Reapplication can have different semantics.

**Entities a brain cannot tell apart** ([12 December 2026](DECISIONS.md#token-identity)). The compiler
decides the twin rule per brain in one place (`binding_findings`). On the linear, mean-pooled
set brain, twins whose presence varies refuse, always-present twins compile, and a
`slot_identity: learned` that would be inert is refused (`BRAIN-SLOT-IDENTITY-INERT`); report
R1 and the `sums_only` stamp go together. Feedforward set brains refuse twins; recurrent ones
compile with R6 and a `history_only` stamp ([VFS §5.1](VFS.md#51-tokens)). Stamps enter no hash. This matches
the q25 rule to refuse or cut what never runs.

Built in #121 on 12 December 2026 (00f971ec). `binding_findings`
(`universe/compilers/observation.py:240`) decides the rule per level; `BRAIN-SLOT-IDENTITY-INERT`
is refused there (`observation.py:181`); the stamps are recorded in every run record a comparison
reads (run database, TensorBoard, checkpoints, evaluation reports, the regression benchmark) and
recomputed on load. `check` reports what a level's brain cannot bind, and near-twins.

### 12.3 One artifact per pack

See §8.3 (issue #19). Built by #124 (13 Dec).

### 12.4 Template expansion (target, not built)

An author can select a versioned, namespaced VFS library or starter,
inspect the expansion and write it out as ordinary editable declarations.
Preserve the selected versions, explicit arguments, definition and use
sites through nested expansions. Expanding a clock or inventory by hand
must preserve the behaviour, permissions and recurring work of the supplied
version. Keep provenance separately from the meaning of the result.
The spelling and the division of work between compiler stages remain open.

If two libraries import the same helper, resolve each pinned version
and record both paths. Share immutable definitions where safe. Each
instance retains its own arguments, names, state and draw sites. Reject
cycles and conflicting resolutions with both origins. Editing an
expansion creates ordinary source for a new revision. Preserve the
published copy and its dependencies for reproducibility.

After expansion, check the [experiment’s explicit permissions](../design/authoring-from-primitives.md#advanced-primitives-and-explicit-enablement)
for every advanced operation. Identify the selecting declaration and the
missing opt-in. A dependency cannot grant permission to itself.

### 12.5 The authoring format (q52)

YAML may turn out to be a poor fit as complexity grows, a concern raised on 11 December 2026.
Nothing in the design depends on YAML as such. The contract is the **compiled, hashed artifact**:
declaration hashes are taken over resolved values, not text or source locations (§9), so the same
world written in another format would compile to the same identity. The parser and its strict
DTOs handle the authoring format in stages 0 and 1 (§2). The cache fingerprints source paths and
captured YAML text (§8.2), and diagnostics locate errors by file and line (§6).
A different authoring format, or several, could sit behind the parser as long
as each lowers to the same DTOs and keeps located diagnostics.

The planned front end that writes configs (HLD.md §1.1) also lowers the pressure on the format:
most authors would never see it, and the format can favour being a clean, diffable record over
being pleasant to type. Templates (§12.4) and Curriculum as Code (CAC.md) are where the growth in
complexity is expected.

**The format stays YAML for now** ([q52](DECISIONS.md#q52), 12 December 2026). The DTOs are the
contract and the web front end will write most configs, so a format change waits until people
hand-author large packs. The alternatives were another format, such as a typed configuration
language, or several formats that lower to the same DTOs.

Template libraries follow the same decision. They are written in YAML
or similar markup that defines relationships between primitives, and are compiled into
something fast (PRIMITIVES.md §4). The format may change later behind
the parser, because the DTOs and the expanded artifact are the contract.

### Constants and level overrides

**Target · [decision of 21 December 2026](DECISIONS.md#experiment-values-and-level-overrides).**
Allow a typed VFS definition wherever the receiving field needs a fixed
value. For example, `ROOMS * CELLS_PER_ROOM` can supply an arena width,
a placement bound and the scale of a report. The compiler can also use
the result inside a live condition. No world needs a mutable copy of it.

1. **Discover and bind.** Collect declarations, replacements, library
   parameters, names and source ranges. Check structure before expansion.
   Build dependencies through named expressions and library calls. Report
   duplicate names, unresolved references and cycles with all involved sites.
2. **Resolve the effective definitions.** Start with pack constants and
   apply each level’s declared replacements at the same type. Recompute
   dependent definitions in that scope. Resolve only closed, deterministic
   expressions using the VFS arithmetic and type rules. A draw with literal
   arguments, a live `tick` and a count taken at reset all require a later
   context. Reject them where a compile-time result is required. Bound
   expansion and constant evaluation before attempting large allocations.
3. **Check every use.** Validate the effective value against the receiver’s
   type, units, shape, range and technical limits before constructing the
   substrate or planning storage. Preserve integer precision. Reject overflow,
   non-finite values and fractional dimensions. Continue to apply the
   family’s strict schema, merge policy, permissions and cross-level checks.
4. **Emit one checked pack.** Retain the original definition, overrides,
   expanded use sites, effective value and dependency path. Derive each
   consuming product’s identity from its effective semantics (§9). Retain
   source and publication identity separately. Recheck derived products
   on load. Explain changes to geometry, storage, action and observation
   layouts, hashes, resume and transfer before launch.

**The scope of the consumer decides.** A pack default can supply an
already level-scoped arena. A change to the constant it uses is legal
without copying the arena into each level. This does not introduce partial
merging of family declarations. A shared product that would vary needs
an explicit declaration of level dependence. Where the product cannot
be specialised, refuse the change and locate the conflicting uses.
Follow dependencies transitively, including when one constant supplies
both kinds of product.

| Illustrative change | Required result |
| --- | --- |
| The pack has 3 rooms of 4 cells. East overrides the room count to 5. | East has width 20. West inherits width 12. Resolving West first gives the same result. |
| A shared group capacity is also derived from that count. | Refuse the implicit split. Show both levels, the override and the path to the shared capacity. Silently keeping 3 for one use would change the meaning too. |
| The author explicitly makes the affected capacity level-dependent, where supported. | Check both products, including dependent layouts and budgets. A downstream shared product still needs its own scope check. |
| An override also makes a private variable visible to East’s actors by changing its exposure declaration. | Refuse even an explicit request to specialise that grant. [Exposure is experiment-wide](VFS.md#44-experiment-wide-exposure-and-per-observer-masks) under q29. A mask can withhold an authorised reading for East’s night shift. |
| The author supplies the current number of workers for the width. | Explain that the count first exists after allocation. An author could choose a fixed maximum and vary occupancy. Never choose a replacement on their behalf. |

The numbers illustrate one pack. See
[compiler design](../design/compiler.md#level-overrides)
for the editing and compatibility consequences.

### Compiler quality

**Design requirements.** The following extend the working pipeline.
The internal format and choice of algorithms remain open. See the
[design walkthrough](../design/compiler.md#compiler-quality)
for what an author should experience.

#### Preserve types and effects through lowering

Use a typed intermediate representation. Carry enough information from
[checking](../../src/townlet/world/expression/checked.py) into every
operation to establish its element type and shape, owner axes,
units, reference kind, possible absence, permitted readers and writers,
evaluation instant, reads, writes, draws and source span. Preserve local
names and expansion origins for errors. Reject a provably wrong assignment
shape or a fractional subject index at the expression. Keep a located
runtime check when the outcome depends on a live value.

For [local wall observations](STRATA.md#74-walls-and-the-structure-token),
preserve the point where a visibility rule applies. A cell filter can
split a region before grouping. Bound the resulting rows across the
supported masks and observer positions. Reject a layout that cannot
hold them. Hiding a completed row cannot create another fragment.

**Built.** Typed [pure functions](../config-schemas/functions.md) are composed of ordinary VFS
expressions and expand before any consumer checks them.
Bind local names in their defining scope and require explicit parameters
for caller data. Two uses of a rota library can each have a local `start`.
Check argument and result types, reject accidental name capture and
keep writes, draws and delayed effects explicit. Apply permissions and
advanced opt-ins after expansion (§12.4).

**Built.** [Functions that write](../config-schemas/functions.md#writing-functions), which [move
functions](DECISIONS.md#move-functions) need, compile to one ordered program over the batch. The
compiler works out the full set of variables each one writes through every helper it calls. It refuses a
declared list that differs and shows the call path to the write. It refuses a writing
function inside an expression.

#### Plan recurring work once

- Resolve constant subexpressions, prebind typed operations and remove
  provably unused work. Preserve observable failures, guards, rounding,
  reduction order and draw identity. Share pure results only across
  equivalent readers, bindings and snapshots. A write can end that reuse
  within a tick. A request to save an earlier answer must survive it.
- Use read and write sets, including history, bounds and publication, to
  avoid copying untouched state for each phase. Today the [phase runner](../../src/townlet/vfs/transition_schedule.py)
  clones supplied values. Consider sparse lookups, indexed memberships
  and deadline queues where recurring scans dominate. Respect [batching
  boundaries](../design/compiler-directed-batching.md) and
  isolation between worlds.
- Explain the expanded cost in terms of stored elements, observation
  width, scans, copies, draw sites and evaluations per decision or
  learning update. Label estimates separately from measurements. Prefer
  more work once at compilation when it saves repeated work.

#### Help the author edit and inspect

Use the same scopes in the editor and compiler, including local bindings,
final measures, reward delivery and write permissions. Support incomplete
buffers, completion, go to definition, find references and safe rename.
For any effective field show its source chain, expected and actual type,
earliest valid instant, affected consumers and contract changes.

Collect independent errors across families and levels once prerequisites
are sound. Suppress cascades. Give the CLI and editor versioned structured
diagnostics with stable codes, ranges, related sites and possible repairs.
Distinguish a specific refusal from a compiler failure. Extend §6 advisories
to unused definitions, dead writes, unintended reads before initialisation,
conflicting selections and indirect disclosure through masks. Preserve
deliberate hidden information and unusual strategies.

#### Reuse checked work within the pack

Track dependencies for checked products under the existing freshness and
compatibility rules. A label change may refresh presentation and source
maps while reusing movement. A change of rank can affect geometry,
visibility, action space, token layout and transfer. Recheck every affected
use and rebind local locations even on a cache hit. Preserve one complete
artifact and the [standalone sharing contract](#sharing-an-experiment).
Cache reuse alone authorises neither resume nor transfer.

---

## 13. Decision index

See [constant scope](#constants-and-level-overrides) and [compiler quality](#compiler-quality)
for the 21 December amendment, §6 for early findings (q25), §8.3 for whole-pack compilation (q35),
§11 for defaults and tiers (q18, q15), §12.1 for seeded bindings and
per-agent rewards (q2, q3) and §12.5 for YAML (q52). The
[eight decisions](DECISIONS.md#decisions-from-the-three-audits)
also govern the next head schema, VFS inputs to learning and admission
of state at a lesson or generation boundary.

---

## 14. Related

- `UAC.md`: what is compiled. `VFS.md`: the ABI. `STRATA.md`: substrates and arenas.
  `BAC.md`: brain and learner. `HLD.md`: the artifact's guarantees.
- `AGENTS.md`: agent groups, brain binding, scoping and pairings. `EXPERIMENTS.md`: measures,
  done, comparison and the settings tiers. `RUNTIME.md`: environment, checkpoint admission and
  custody.
- `docs/config-schemas/declarations.md`: discovery, the family table, scope and identity rules,
  arenas, and `check`.
- `scripts/validate_compiler_cli.py`, `.github/workflows/config-validation.yml`: the CI gate.
- `scripts/no_defaults_lint.py`, `.defaults-whitelist.txt`, `.defaults-ratchet`: the source lint.
