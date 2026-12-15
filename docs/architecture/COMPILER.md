# The Universe Compiler

Document date: 2026-12-11, updated 2026-12-13 for main 00f971ec.
Status: Decided design. Rulings are John's, 11-13 Dec 2026, numbered as in
[OPEN_QUESTIONS](OPEN_QUESTIONS.md) (decisions log: [CHANGES](CHANGES.md)).

File:line evidence cites main 07b865072 (11 Dec) unless it names 00f971ec. *Landed since*
notes mark what PRs #121-#125 changed on 12-13 Dec; where a note and older text disagree,
the note is current.

The compiler turns a config pack into one frozen, hash-stamped `CompiledUniverse`. The runtime,
the training pipeline, checkpoint admission, the evaluator and the live-inference server consume
that artifact and nothing else: "compile once, execute many". It is the fifth pillar. It is where
"no Python" is enforced: whatever an author can mean must be declarable, and whatever cannot run
must be refused here, with its `file:line`, before a world is built.

- **Source:** `src/townlet/universe/` (`compiler.py`, `families.py`, `declarations.py`,
  `raw_configs_v21.py`, `stages.py`, `errors.py`, `error_codes.py`, `source_map.py`,
  `symbol_table.py`, `compilers/`, `validation/`, `loaders/`, `dto/`, `behavior_check.py`).
- **Artifact:** `src/townlet/universe/compiled.py` (`CompiledUniverse`).
- **CLI:** `python -m townlet.universe {compile,inspect,validate,check}` (`universe/__main__.py`).
- **Context:** `UAC.md` (what is compiled), `VFS.md` (the ABI it compiles to), `STRATA.md`,
  `BAC.md`, `HLD.md` (what the artifact guarantees), `AGENTS.md` and `EXPERIMENTS.md` (target
  declarations the compiler will need to own). README is the status authority for what ships.

---

## Status at a glance

| Capability | Status | Evidence (main 07b865072) |
| --- | --- | --- |
| Nine-stage pipeline, one stage vocabulary | Built | `universe/stages.py:8-26` (`CompilationStage`); `universe/compiler.py:98-298` |
| Declaration discovery, merge and provenance by wrapper and scope | Built | `universe/declarations.py:166`; `universe/families.py:317` (`FAMILIES`) |
| Expression type checker in per-site read contexts | Built | `universe/compilers/expressions.py:101` (`resolve_expressions`); `world/expression/checked.py:135`; `vfs/namespace.py:209-338` |
| Expression domain errors (run time, per world) | Built | #91; `world/expression/domain.py:9` |
| `rules` and named phases lowered into the transition schedule | Built | #91; `vfs/transition_schedule.py:244-306`; `vfs/transition_graph.py:25-39` |
| Legality, terminals, rewards, interactions, item spawns, token spec lowered per level | Built | `universe/compiler.py:461-638` (`_compile_level`) |
| Static refusals of statically dead levels | Built | `NO_LEGAL_ACTION`, `universe/compilers/legality.py:164-173` |
| `check`: sampled behavioural probe | Built (sampling only, not in CI) | `universe/behavior_check.py`; `universe/__main__.py:331-361` |
| Cache with content and provenance fingerprint; verified reload | Built | `universe/compiler.py:694-870`; `universe/compiled.py:963-985` |
| World and brain/learner compiled into one artifact, with cross-checks | Partly built | `brain` and `learner` are families; replay/brain/run cross-checks at `universe/validation/semantics.py:562-612` |
| One artifact per pack (drop `primary_level`, issue #19) | Built (#124, 13 Dec) | At 00f971ec: `UniverseCompiler().compile(pack, *, use_cache, write_cache)` (`universe/compiler.py:143`); one cache file per pack (`compiler.py:811`); §8.3 |
| Agent/brain pairings and brain scoping as compiled declarations | Target (not built) | No such family in `FAMILIES`; see `AGENTS.md` |
| Compile-time refusal of surface that parses but cannot run | Partly built | §12.2 lists what still parses and does nothing; #125 cut `for_each … as:` |
| Twin rule per brain; `history_only` and `sums_only` stamps in run records | Built (#121, 12 Dec) | At 00f971ec: `binding_findings` (`universe/compilers/observation.py:240`); §12.2 |
| "No hidden defaults" enforced for every authored field | Partly built | `extra="forbid"` is enforced; omitted fields can still default (§11) |

---

## 1. Scope

- **Input:** one config pack: every `.yaml`/`.yml` document under the pack directory, recursively,
  outside dot directories. Content identifies the declaration family; the path (pack root versus
  `levels/<id>/`) identifies scope. Filenames are transport. Contract:
  `docs/config-schemas/declarations.md`.
- **Output:** an immutable `CompiledUniverse` holding the parsed declarations, each level's
  compiled products (action space, legality, transition schedule, terminals, reward program,
  interaction programs, item spawn program, `TokenSpec`), the shared products (VFS profiles,
  effect catalog, history requirements) and the identity hashes.
- **Consumers:** `VectorizedHamletEnv` (via `CompiledUniverse.create_environment`), the training
  pipeline, checkpoint admission, `scripts/evaluate_policy.py` and the live-inference server.
- **Out of scope:** substrate implementations (`STRATA.md`) and the runtime (`RUNTIME.md`). The
  brain and learner are not compiled into networks here; they are compiled as declarations
  (validated, cross-checked and hashed), and the runtime builds the networks from them (`BAC.md`).

The compiler's job has two halves, and the split matters for authors:

- **`compile` refuses** what cannot work: a pack that does not parse, does not type-check,
  references something undeclared, writes where it may not, exceeds a safety limit, cannot place
  its arena, or has a level on which no action can ever be legal. Every refusal is located.
- **`check` reports** what looks wrong but might be intended: actions that are indistinguishable,
  actions never legal, terminals never fired, states with no legal action. It samples; a clean
  result is not a proof (§7).

---

## 2. The pipeline (built)

`CompilationStage` (`universe/stages.py:8-26`) is the single authority for stage numbering; log
markers and diagnostics cite it. `UniverseCompiler.compile` (`universe/compiler.py:98-298`) runs:

| # | Stage | What it does | Where |
| --- | --- | --- | --- |
| 0 | Preflight | The pack directory exists; discover and classify every declaration (wrapper, scope, duplicates, symlinks); derive the content-addressed cache name; return a fresh cached artifact if there is one | `loaders/preflight.py:15`; `declarations.py:166`; `compiler.py:111-148`, `757-784` |
| 1 | Parse | Validate every declaration against its strict DTO, reporting the whole roster before raising; resolve the level clock-period reference | `raw_configs_v21.py:96` (`from_declarations`); `families.py` lowering hooks; `clocks.py` |
| 2 | Limits | Safety caps: affordances, actions, variables, item types, item profiles, grid cells, cache size, `max_active_effects` per scope | `validation/limits.py:18-26, 29` |
| 3 | Semantics | Build each level's substrate from stratum and arena; cross-family checks (vocabularies, multi-tick affordances against the clock, enabled affordances, item and arena placement, brain/learner/run compatibility); arena reachability | `compiler.py:161-169`; `validation/semantics.py:674` (`validate_v21_semantics`), `325` (`validate_arena_reachability`) |
| 4 | Symbols | Register variables, actions, affordances and items; refuse duplicates | `validation/references.py:15`; `symbol_table.py` |
| 5 | Resolve | Walk cross-declaration references; type-check every expression in its read context (§4); resolve presentation references; check static write targets | `validation/references.py:48`; `compilers/expressions.py:101`; `compiler.py:300-339`; `validation/static_access.py:89` |
| 6 | Shared | Compile the `variables` declaration into the global, agent and item profiles; collect history-ring requirements; build the effect catalog metadata | `compiler.py:360-380`; `compilers/vfs.py:97` |
| 7 | Levels | Per level: action space, legality, token spec, VFS hashes, transition schedule (rules included), family hashes, interaction programs, terminals, item spawn program, reward program | `compiler.py:397-638` |
| 8 | Emit | Refuse if the pack changed during compilation; build the `CompiledUniverse`; write the cache atomically | `compiler.py:259-297`, `640-692` |

Stages 1 to 8 log an INFO marker (`Stage N: …`); stage 0 does not log one. Two ordering details
the table hides:

- The effect catalog is lowered to programs **after** the level stage (`compiler.py:234-257`),
  though its errors carry the Shared stage label. (At 07b865072 this was because it was bound to
  the primary level's variable roster; see the note below.)
- A cache hit at stage 0 returns before stage 1, so `compile` on an unchanged pack runs none of
  the checks; `validate` and `check` always compile without the cache (`__main__.py:321-339`).

*Landed since (#121, #124, #125; 00f971ec):* the pipeline is `universe/compiler.py:143-304`. Stage 0
no longer sees a primary level: the cache file is named by the provenance id (`compiler.py:811`).
The meter and cascade caps and the opening-hours, cost and cascade cross-checks went with the
`bars` family and affordance `costs`/`opening_hours` (#121); stage 2 caps `max_active_effects` at
64 per scope (`universe/validation/limits.py:27`, `CONFIG_LIMIT_EXCEEDED`, #125). The effect
catalog is lowered from the pack's own variable roster (`pack_registry_variables`,
`compiler.py:253-262`), not a primary level's.

---

## 3. Declaration authority: `families.py`

`universe/families.py` owns the closed vocabulary. Each `Family` (line 152) declares its wrapper
key, schema, scope (`PACK`, `LEVEL`, `LEVEL_WITH_PACK_DEFAULT`, `PACK_REPLACEABLE_PER_LEVEL`),
whether it is required, its merge policy (singleton or catalog with per-list member identity),
its identity role (`GATES_RESUME`, `RECORDED`, `NONE`) and optional hooks for validation,
lowering or a projected identity. A family schema that does not forbid extra fields refuses to
register (`families.py:174-176`). Adding a family means registering it here; discovery, merge,
hashing, encoding, decoding and checkpoint stamping all follow from the registry
(`scoped_families`, `artifact_hash_fields`, `encode_families`, `decode_families`,
`checkpoint_fields`, lines 455-627).

The family table, with scopes and roles, is in `docs/config-schemas/declarations.md` and is not
repeated here. Two projected identities are worth knowing: the `rules` hash is computed over the
lowered rule program, not the authored text (`families.py:243-246`), and the `items` catalog has
no identity when it declares no item arena (`families.py`, `items` entry).

---

## 4. Expression checking (built)

Every authored expression is checked once, at stage 5, by `resolve_expressions`
(`compilers/expressions.py:101`) through `check_expr` (`world/expression/checked.py:135`) and the
type checker (`world/expression/type_checker.py:45`):

- **Read contexts.** Each site is checked in the context of the code that will evaluate it:
  global and agent expressions, transition writes and rules, action predicates, terminal
  predicates, spawn predicates, reward terms and potentials, interaction and effect pipelines
  (`vfs/namespace.py:209-338`). A context fixes what may be read: for example a potential may not
  read random draws or this tick's interactions, and a terminal cannot read `item.x`.
- **One spelling per reference.** A bare `x` is a registry variable, `item.x` the bound item's
  state; old spellings (`bar.x`, `vfs.x`) are refused naming the accepted one.
- **Types and shapes.** Operand types, vector widths, index ranges, literal ranges (a float
  literal beyond float32 is refused), the boolean type of predicates, and the shape of a value
  against its write target's scope.
- **Facts about the pack.** Whether the substrate is aspatial (position functions refused),
  which affordances exist and which are deployed per level.
- **Location.** Each problem is reported at the expression's authored `file:line`, with a code
  (`EXPRESSION-*`, `TERMINAL-PREDICATE`, `LEGALITY-PREDICATE`, `VTC-WRITE-TYPE`, `DRIVE-TERM`,
  and others in `error_codes.py`).

**Domain errors are run-time, and per world.** The checker cannot know that `log(x)` will meet a
non-positive `x`. Evaluation is eager: an out-of-domain operation marks only its own world's lane,
and the site raises `ExpressionDomainError` (naming the site and the worlds) only when a marked
value is selected and used in a live world (`world/expression/domain.py:9`). A drive term raises
`NonFiniteRewardError` naming the term (`environment/reward_ledger.py:9`). Authors guard with
`where`, `if`, `and` and `or`. Reference: `docs/config-schemas/expressions.md` ("World axis").

> **Note on pack-scope sites.** Pack-scope expressions (variable definitions, effect and item
> commands) are checked in the primary level's namespace (`compilers/expressions.py:107`). This is
> part of what #19 must undo (§8.3).
>
> *Landed since (#124, 00f971ec):* undone. Each pack-scope operand is checked once per level, in
> namespaces that differ only by deployed affordances; the pack operand table takes the first
> level's form, and an engine assert checks that later levels agree
> (`universe/compilers/expressions.py:105-124`).

---

## 5. Lowering (built)

Stage 7 lowers each level's declarations into executable, hashable programs
(`compiler.py:461-638`):

- **Action space and legality.** Substrate movement, `INTERACT`, custom actions in authored order,
  then item actions; each action's `when` and each affordance's `available_when` and `requires`
  become a legality program (`compilers/legality.py:104`). A level on which no enabled action can
  ever be legal is refused (`NO_LEGAL_ACTION`, `legality.py:164-173`).
- **Transition schedule.** `lower_transition_schedule` (`vfs/transition_schedule.py:244-306`)
  binds every dynamic to the closed phase graph (`vfs/transition_graph.py:25-39`): action writes
  (with affordance occupancy claims), interaction progress, the `rules` program, and a bounds
  clamp at `clamp_and_validate` for every bounded engine-writable variable. *Landed since (#121,
  00f971ec):* the generated affordance gates, passive depletion, modulations and threshold
  cascades are gone; depletion, recovery and cascades are authored rules, hours are
  `available_when`, and a modulation is a `let` in a command list
  (`vfs/transition_schedule.py:234-286`). Rules are lowered from the
  level's effective `rules` declaration (`transition_schedule.py:283-285`); an `acted("A")` naming
  an action outside the level's action space is refused. Write-shape, phase and scope refusals
  leave as located `VTC-WRITE-TYPE` or `UAC-STATIC-WRITE` errors (`compiler.py:548-566`).
- **Terminals.** Lethal meter flags lower to failure terminals ahead of the authored list
  (`compilers/terminals.py:123-139`). *Landed since (#121):* there are no lethal flags; a lethal
  bound is an authored failure terminal.
- **Rewards.** The drive lowers to the level's `reward_program`, bound to the terminal program
  and γ (`compilers/rewards.py:549`).
- **Interactions and effects.** Affordance and item pipelines lower to command programs
  (`compilers/effects.py:151`); the effect catalog lowers once per pack (`compilers/effects.py:112`).
- **Item spawns.** `items_appearance` predicates lower to a spawn program
  (`compilers/vfs.py:184`).
- **Observation.** The level's `TokenSpec` is built with its exposure, capacity and identity
  refusals; the brain's encoder decides whether the slot-identity check applies
  (`compilers/observation.py:112`; `compiler.py:510-528`).

---

## 6. Diagnostics

Every refusal is a `CompilationMessage` with a code, a message and a location
(`universe/errors.py:10`). Collectors accumulate problems and raise once
(`CompilationErrorCollector.check_and_raise`, `errors.py:90`), so an author sees all of a stage's
failures in one run. Locations come from discovery's source map, keyed by family, scope and
entity rather than filename, so they stay right after a file is moved or split. The CLI prints
`[CODE] file:line - message` and exits 1, never a traceback; a refusal raised below the CLI
without its own code is reported as `UNCLASSIFIED_REFUSAL` (`__main__.py:382-394`).

The code catalog is the `ErrorCode` enum (`universe/error_codes.py`); read it rather than a copy.
The numbered `UAC-RES-001`/`UAC-VAL-*`/`DAC-REF-*` vocabulary of older documents is gone.

**There is almost no warning channel.** The only non-refusal output from compilation is the token
census advisory for a `mean` aggregator, logged with `logger.warning`
(`compilers/observation.py:153-158`; `compiler.py:532-533`), stored on the level and shown only
in `inspect --format json` as `token_advisories` (`__main__.py:301`). Everything an author should see and might intend belongs to `check`.

> **Open question for John:** Should "looks wrong but may be intended" findings that are cheap to
> find statically (an effect scope with budget 0, an item `tags` list, a `for_each … as:` name)
> become a compile-time advisory channel, or stay out of `compile` entirely and move to `check`?

> **John's ruling (12 Dec 2026, CHANGES.md q25):** Everything advisory goes in `check`; `compile` only accepts or refuses.

*Landed since (#121, 00f971ec):* the census advisory is still logged during compile
(`universe/compiler.py:538-539`), and `inspect --level` prints it as `ADVISORY:` lines beside the
level's `degraded:` stamp lines (`universe/__main__.py:198-201`). The stamps (`history_only`,
`sums_only`, §12.2) are recorded facts, not refusals or advisories. *Not built yet:* q25's move of
the advisory out of `compile` into `check`.

---

## 7. `check` versus `compile`

| | `compile` / `validate` | `check` |
| --- | --- | --- |
| What | Static analysis of the whole pack, every level | One seeded CPU world of one level, sampled for N ticks |
| Refuses or reports | Refuses (exit 1) | Reports; exits 1 only on an indistinguishable action group or a state with no legal action |
| Finds | Parse, type, reference, scope, phase, limit, arena and static-legality errors | Actions whose successors are bitwise identical wherever they are co-legal; actions never legal; authored terminals never fired; dead ends |
| Proof | A refusal is definite | A finding is about the sample; a clean result is not a proof |
| In CI | Yes: `scripts/validate_compiler_cli.py` validates every pack under `configs/` (every level; at 00f971ec there is no primary level, `scripts/validate_compiler_cli.py:36`), from `.github/workflows/config-validation.yml` | No |

`check` compiles without the cache, then branches every legal action from the same world state
at each sampled tick, comparing world state, physical reward, termination and truncation
bitwise; no learner runs (`behavior_check.py`; `__main__.py:331-361`). Its required arguments are
`--level`, `--ticks` (positive) and `--seed` (nonnegative).

An independent viewer follows the same chosen actions and episode resets once. Its
pre-action state supplies a snapshot for the other legal actions. Each alternative
restores into a separate scratch viewer. This includes the RNG streams, history,
inventory, live effects and delayed work. The checker compares restored states and
checks the chosen trajectory against the independent viewer, including rewards,
fired terminals and episode boundaries. A disagreement stops the check.

For T sampled ticks with A legal actions per tick, this uses at most T × (A + 1)
physical steps. Restoring and comparing each branch still costs time proportional
to its current state. The checker also compares each pair of legal actions.
These snapshots belong to the CPU checker only. They grant no training resume
authority and create no new checkpoint format.

---

## 8. Artifact, cache and provenance (built)

### 8.1 The artifact

`CompiledUniverse` (`universe/compiled.py:306`) holds the pack's family values and hashes, the
shared products and `all_levels` (one `LevelMetadata` per level). Navigation: `available_levels`,
`get_level`, `to_level`. Instantiation is `create_environment(*, num_agents, level_name, device,
world_roster, training_seed, lane_world_ids)`: six keyword-only arguments, all required
(`compiled.py:994-1030`). The artifact schema version is `COMPILED_SCHEMA_VERSION`
(`compiled.py:245`); an artifact of any other version is refused on load. Do not copy the number
into documents.

*Landed since (#121, #124; 00f971ec):* `CompiledUniverse` is at `universe/compiled.py:324`;
`available_levels` and `get_level` remain (`compiled.py:501-507`), and a level's public shape is
`universe.level_summary(name)` (`LevelSummary`, `compiled.py:509`). `UniverseMetadata` holds
pack-scope facts only, and each level carries its own `brain_hash`. `create_environment` is
gone: an environment is built by `VectorizedHamletEnv.from_universe(universe, *, level_name,
num_agents, device, world_roster, training_seed, lane_world_ids)`
(`environment/vectorized_env.py:1102`, `environment/env_factory.py:36-46`), all keyword
arguments required. The schema version constant is `compiled.py:257`. For training, the compiler
expands the [run's world count](../config-schemas/run.md) into the ordered IDs `w0` through
`wN-1` (q58). `inspect` exposes them per level. The low-level environment also serves viewers
and explicitly selected world IDs. Training always uses the compiled roster.

### 8.2 Cache

- **Path:** `<pack>/.compiled/universe-<primary_level>.msgpack`, one file per requested primary
  level (`compiler.py:808-817`). Each file still holds every level; the primary level selects the
  file name, the pack-level brain hashes and the namespace for pack-scope checks.
  *Landed since (#124, 00f971ec):* one file per pack,
  `<pack>/.compiled/universe-<provenance_id[:16]>.msgpack` (`compiler.py:811`); writing it removes
  every other `universe-*.msgpack` in the directory (`compiler.py:701`), and an old artifact copied
  to the current address is not served. There is no primary level.
- **Fingerprint:** `config_hash` is SHA-256 over each consumed document's pack-relative path and
  its YAML normalized with sorted keys (`compiler.py:833-840`): it is a transport fingerprint and
  moves when a file moves. `provenance_id` folds in `config_hash`, the resolved pack path, the
  compiler version, a SHA-256 over every `.py` file of the installed `townlet` package, and the
  Python, torch and pydantic versions (`compiler.py:694-717`, `842-892`). The git SHA is recorded
  as `metadata.compiler_git_sha`, not a cache input.
- **Freshness:** a cached artifact is used only if it was compiled from this pack path, with equal
  `config_hash` and `provenance_id`, and no pack file is newer than it (`compiler.py:719-750`,
  shared by `compile` and `inspect`). A pack copied with its `.compiled/` recompiles.
- **Write:** the compiler re-discovers the pack before emitting and refuses a concurrent edit
  (`CONFIG_CHANGED`, `compiler.py:261-273`); the file is written to a temporary directory beside
  the target and replaced atomically (`compiled.py:963-977`). A failed write fails the compile
  (`CACHE_WRITE_FAILED`).
- **Reload:** loading recomputes family hashes and rebuilds the VFS profiles, effect catalog,
  action products, reward program, token spec and transition schedule from the stored
  declarations, and refuses any stored product or digest that disagrees, by field name
  (`compiled.py:641-960`). On the compile fast path an artifact that fails to load is logged and
  recompiled (`compiler.py:786-806`); a mislabelled primary level is refused
  (`ARTIFACT_LOAD_REFUSED`, `compiler.py:123-142`). (The primary-level check went with #124.)

### 8.3 Per-level artifacts and issue #19 (built, #124)

*Landed since (#124, 13 Dec; 00f971ec):* built. `UniverseCompiler().compile(pack, *, use_cache,
write_cache)` compiles every level into one `CompiledUniverse` (`universe/compiler.py:143`); the
`--primary-level` flag is deleted; `compile` and `validate` print one row per level; `inspect`
takes an optional `--level`, and an unknown `--level` on `inspect` or `check` is refused
`LEVEL_UNKNOWN` (`universe/__main__.py:323, 390`). All three leaks below are closed: pack-scope
operands are checked per level (§4), the effect catalog reads the pack roster (§2), and each level
carries its own `brain_hash`. Consumers name their level, and the checkpoint key is `level_name`
(`training/checkpoint_utils.py:84, 418`). The text below records the state at 07b865072.

Today `compile`, `validate` and `inspect` (on a pack) require `--primary-level`, and the library
call refuses `primary_level=None` (`compiler.py:102-103`). The primary level leaks into
pack-wide work in three places:

- pack-scope expressions are type-checked in the primary level's namespace
  (`compilers/expressions.py:107`);
- the effect catalog is bound to the primary level's variable roster (`compiler.py:238-245`);
- the pack's level-replaceable hashes (the brain's) are taken from the primary level
  (`families.py:500-506`).

The target (README "One artifact per pack: Intended"; vision.md: "world and mind pass through one
compiler into one content-addressed artifact per pack"; the remediation STATUS, deleted by #125,
ordered it after the hash move) is one artifact per pack, with every level addressable and no
primary level.

> **Open question for John:** With one artifact per pack, is the cache keyed by pack content
> alone, and does a training run name its level at launch rather than at compile?

> **John's ruling (12 Dec 2026, CHANGES.md q35):** The cache is keyed by pack content alone, and a training run names its level at launch, not at compile.

*Landed since (#124):* q35 is built. The cache name is the provenance id, which folds in pack
content and also the resolved pack path and tool versions (§8.2); the run names its level at
launch (`resolve_launch`, `config/resolved_launch.py:38`).

---

## 9. Identity and hashes

Do not count hash fields in a document; they are generated. The sources are:

- **Declaration hashes:** one per family with an identity role, at pack and level scope
  (`families.py:488-514`, `_scope_hashes`, `artifact_hash_fields`). Hashes are over resolved
  values (checked expression trees, resolved clocks), not text or source locations, so respelling
  an expression that parses identically or moving a file does not move them.
- **VFS and token hashes:** `variable_schema_hash`, `observation_schema_hash`,
  `action_schema_hash`, `transition_graph_hash` and `expression_schema_hash`, combined into
  `vfs_hash`; `token_type_schema_hash` (the transfer contract) and `layout_hash` (the flat-network
  contract) (`compiler.py:530-574`).
- **Which gate resume:** `checkpoint_fields` and `resume_gate_hash` project the registry's roles
  onto checkpoint stamps (`families.py:607-627`). `experiment`, `evaluation_worlds`,
  `evaluation` and `measures` have their own recorded identities. Episode results
  carry the measure declarations. A reporting-only edit leaves resume compatible.
  The selected `level.progress_measure` and its resolved declaration contribute to
  `level_hash` and gate resume. `presentation` and `action_labels` have no identity.
  Checkpoint admission itself is
  `HLD.md`'s and `RUNTIME.md`'s subject.

`config_hash` is a cache fingerprint, not an identity: two packs with identical semantics in
different files have equal family hashes and different `config_hash`.

---

## 10. Usage

Usage at main 00f971ec (*landed since*, #124: `--primary-level` is deleted):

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
`STALE` with its reasons, or `UNKNOWN` when the source pack is gone (`__main__.py:217-226, 313-316`). From Python:

```python
from pathlib import Path
from townlet.universe.compiler import UniverseCompiler

universe = UniverseCompiler().compile(Path("configs/default_curriculum"))
level = universe.get_level("L1_full_observability")
level.token_spec.total_dims    # flat observation width: ask, never copy into a document
level.token_spec.census        # token type -> slot count
```

Tests: `tests/test_townlet/unit/universe/`. Running them needs the project's environment
(`uv sync`), which this pass did not do.

---

## 11. No hidden defaults, and the three settings tiers

### 11.1 How "no hidden defaults" is enforced today

John's rule: no hidden defaults; every setting lives in exactly one tier. Today's enforcement has
three layers, and none of them is complete:

1. **Unknown keys are refused.** Every family schema must forbid extra fields
   (`families.py:174-176`), so a typo or a removed key fails at its `file:line`.
2. **Required fields have no default.** A DTO field with no default must be authored; omitting it
   is a load error. Most world-physics fields are written this way (terminals, drive,
   learner, run, variables' core fields; `bars` was one until #121 deleted the family).
3. **A CI lint counts defaults in the Python source.** `scripts/no_defaults_lint.py` runs over
   `src/townlet/` in `.github/workflows/lint.yml:61-69`. It flags function and lambda parameter
   defaults, `dict.get`/`setdefault` and `os.getenv` defaults, calls with `default=` or
   `default_factory=`, and `a or b` / ternary assignments (rules `DEF001`, `DEF002`, `CALL001`
   to `CALL003`, `ASG001`, `ASG002`; `scripts/no_defaults_lint.py:192-268`). Findings must be
   whitelisted in `.defaults-whitelist.txt`, and **`.defaults-ratchet` holds the exact number of
   whitelisted findings**: the check fails if the count rises or falls
   (`no_defaults_lint.py:566-580`). #120 lowered it to 353. *Landed since:* at 00f971ec it
   reads 324 (#125 lowered it from 325).

What the ratchet does not do:

- **It counts the whole package**, not the author-facing surface: the demo runner, recorder,
  TensorBoard logger and network code are blanket-waived alongside config DTOs, so the number
  says nothing about how many defaults an author can reach.
- **It blanket-waives config DTO files** that authors write against: `config/actions_config.py`,
  `affordances_v2_config.py`, `environment_config.py`, `brain_config.py`, `effects_config.py`,
  `items_config.py`, `stratum_config.py` and `universe/raw_configs_v21.py`
  (`.defaults-whitelist.txt:133-142`). Example: an affordance's `costs` and `costs_per_tick`
  default to empty (`config/affordances_v2_config.py:96-103`). *Landed since (#121, 00f971ec):*
  `costs`, `costs_per_tick` and `opening_hours` are removed and refused with the authored
  replacement named (`config/affordances_v2_config.py:35-39`); the waiver lines are now
  `.defaults-whitelist.txt:132-141`. Item hooks still default to empty, for example `on_pickup`,
  `on_use` and `on_drop` (`config/items_config.py:86-99`).
- **It cannot see annotated class-field defaults.** `x: T | None = None` and `then: list[...] = []`
  carry no `default=` keyword, so the lint does not flag them (`no_defaults_lint.py:224-228`
  checks only `or` and ternary values), nor a positional `Field(None, alias=...)`. Pydantic DTOs
  use both, for example `config/effects_config.py:119-160` and `config/variables_config.py:67-81`.
  Many of these are "absent" markers that a validator then refuses when inconsistent (one command
  kind per effect node), so not every one is a hidden behaviour, but the lint cannot tell which.
- **The compiler itself reports nothing** about which defaults a pack relied on.

> **Decided (q18), not built yet:** Make "no hidden defaults" a compiler property rather than a source
> lint: the compiler refuses any authored-surface field whose value came from a schema default,
> unless that field is declared to belong to a named tier (§11.2) that supplies it visibly; and
> `inspect` lists, per family, every value that did not come from the pack's own text. The
> source lint then covers only runtime code.

*Not built yet (q18), at 00f971ec:* the source lint still enforces the rule. Affordance defaults
went with #121; item, action and rule defaults remain, for example an action's `writes` and
`source_affordance` (`config/actions_config.py:37, 44`) and the derived rule `phase`, `priority`
and `telemetry_label` (`config/rules_config.py:89, 94, 101, 142`).

### 11.2 The three tiers (mapping is a proposal)

John's tiers: a **define** ("just the physics of the world"), **operator config** ("stuff you
probably shouldn't change but might anyway") and **user-level settings**. The code has no tier
mechanism today: every setting is a declaration in the pack, layered only as pack default versus
level replacement. `EXPERIMENTS.md` owns the tier design. As a starting point:

> **Proposal (not decided):** a first mapping of today's families onto the tiers.
>
> | Tier | Families today | Unclear |
> | --- | --- | --- |
> | Define (physics) | `stratum`, `arena`, `variables`, `affordances`, `environment`, `actions`, `rules`, `effects`, `items`, `items_appearance` and the vision and clock fields in `level` (q62) | `terminals`, `drive` and the remaining level settings |
> | Operator config | `brain`, `learner` | whether a beginner ever edits these; the many waived Python defaults (§11.1), which belong here or nowhere |
> | User settings | `run` (seed, worlds, episodes, envelope), `evaluation`, `experiment` | `presentation` and `action_labels` (display only, no identity) |
>
> (`bars` was a Define here until #121 deleted the family; meters are `variables` and their dynamics
> are `rules` and `terminals`.)

**Built in 0.2.1 (q46, q62).** The compiler requires one `level:` declaration per level.
Its `active_vision`, `vision_range`, `active_temporal` and `day_length` are defines. The
registry hashes the authored payload as `level_hash` for resume. An authored clock link
stays in the artifact and `universe/clocks.py` resolves it against the variable declaration
both at parse and on load. The resolved `LevelConfig` is available through
`CompiledUniverse.get_level(name).settings`. See [level settings](../config-schemas/declarations.md#level-settings).

> **Open question for John:** Is a tier a property of a family (as above), of a field (so
> `level.enabled_actions` can be physics while `level.episode.time_limit` is a user
> setting), or of a file the user is given? And must every tier live in the pack, or may operator
> config live outside it and still be hashed?

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q15):** A tier is a property of each field. Operator config may live outside the pack (decided 12 Dec 2026): it describes the machine rather than the experiment, and every value is recorded in the run record.

---

## 12. Target design

### 12.1 One compiler for world and brain (target, partly built)

The brain already rides inside the artifact: `brain` (pack, replaceable per level) and `learner`
(per level) are families, validated, hashed and resume-gated like the world. The compiler already
reasons across them: the encoder decides the token slot-identity check (`compiler.py:510-528`),
and learner replay, brain memory, run horizon and world count are cross-checked
(`validation/semantics.py:562-612`: `REPLAY_KIND_INCOMPATIBLE`,
`FLAT_REPLAY_CAPACITY_BELOW_POPULATION`, `FLAT_REPLAY_UNTRAINABLE`,
`RECURRENT_REPLAY_UNTRAINABLE`, `EVALUATION_TRAINING_SEED_COLLISION`).

Not built, and needed by `AGENTS.md`'s agent model:

- **Agent groups** as declarations: how many instances of which variable group live in each
  world (today implied: one per world, S1).
- **Brain binding and scoping:** a brain bound to all, half, one or a random set of agents, so
  several brains can compete in one run.
- **Explicit agent/brain pairings** the user nominates.
- **Declared action filters** for the brain pipeline (perceive, remember, evaluate, filter, act),
  per vision.md and `BAC.md`.

> **Proposal (not decided):** Pairings and scopes are a family of their own, compiled and hashed
> like any other, so that two runs differing only in which brain drives which agents have
> different identities and can be compared. A random scope names its seed and whether it is drawn
> once per run or per episode, and the draw is recorded in the artifact or the run.

> **Open question for John:** Is a random brain set drawn once per run or once per episode? Either
> way it must be seeded and recorded; the compiler needs to know which to hash.

> **John's ruling (12 Dec 2026, CHANGES.md q2):** A random brain set is drawn by a required setting with no default, `per_run` or `per_episode`, and both are built. The draw is seeded and recorded either way. Per run is the easier one to compare.

> **Open question for John:** Does each brain optimize only its own agents' reward? The compiler
> would then lower one reward program per brain scope rather than one per level.

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q3):** Each agent's reward is computed from its own row; team terms only where declared.

### 12.2 Refusing what parses but cannot run (target, partly built)

vision.md: "an accepted option that nothing consumes is deleted, not kept for later." #80 deleted
a large inert surface. What still parses and does nothing on main 07b865072:

| Surface | Evidence |
| --- | --- |
| `for_each … as:` in effect commands | `config/effects_config.py:141`; never read after `effects/parser.py:89` |
| Item `tags` (required) | copied at `compilers/effects.py:215`, `items/manager.py:447`; never read |
| Effect scope budget of 0; no ceiling on `max_active_effects` | `config/effects_config.py:320` |
| Five normalization kinds that parse but never compile (`none`, `zscore`, `one_hot`, `rank_scaled`, `masked_value`) | read-up §3, `VFS.md` |
| `clamp` and `last_write_wins` compositions behaving as `overwrite` | read-up §3 (`vtc.py:630`), `VFS.md` |
| Rule `effect` label and `telemetry_label` with no emitter | read-up §3, `docs/config-schemas/rules.md` |

The last three rows are VFS surface and were not rechecked on this pass; `VFS.md` owns them.

*Landed since (#125, 00f971ec):* `for_each … as:` is deleted, and `for_each: active_effects` is
refused at compile (`[EFFECT-COMPILE]`). `max_active_effects` now has a ceiling of 64 per scope
(`universe/validation/limits.py:27`), but a budget of 0 still parses (`Field(ge=0)`,
`config/effects_config.py:330`). Item `tags` are still required and unread
(`config/items_config.py:140-144`), and `clamp` and `last_write_wins` still store as `overwrite`
(`STORING_COMPOSITIONS`, `vfs/vtc.py:646`). The remaining rows are lane 2 work under q25.

> **Decided (q25), partly built:** Each row is either built out or refused at compile, as one rule of
> the compiler: a field is accepted only if some compiled product or runtime path reads it, and a
> test proves the read.

> **John's ruling (12 Dec 2026, from his local Hamlet session, made exact in v3):** the compiler
> decides the twin rule per brain in one place (`binding_findings`). On the linear, mean-pooled
> set brain, twins whose presence varies refuse, always-present twins compile, and a
> `slot_identity: learned` that would be inert is refused (`BRAIN-SLOT-IDENTITY-INERT`); report
> R1 and the `sums_only` stamp go together. Feedforward set brains refuse twins; recurrent ones
> compile with R6 and a `history_only` stamp (VFS.md §5.1). Stamps enter no hash. This matches
> q25's "refuse or cut what never runs".

*Landed since (#121, 12 Dec; 00f971ec):* built as ruled. `binding_findings`
(`universe/compilers/observation.py:240`) decides the rule per level; `BRAIN-SLOT-IDENTITY-INERT`
is refused there (`observation.py:181`); the stamps are recorded in every run record a comparison
reads (run database, TensorBoard, checkpoints, evaluation reports, the regression benchmark) and
recomputed on load. `check` reports what a level's brain cannot bind, and near-twins.

### 12.3 One artifact per pack

See §8.3 (issue #19). Built by #124 (13 Dec).

### 12.4 Template expansion (target, not built)

John ruled on 11 Dec 2026 that core holds primitives and that conveniences such as an inventory
are "value add" (`PRIMITIVES.md` §1). The compiler side of that:

> **Proposal (not decided):** an expansion stage before family parsing. A pack selects a template
> by namespace, name and version (`std/inventory@1`); the stage expands it into ordinary
> declarations, records the expansion in the artifact, and keeps a source map so a diagnostic in
> expanded content names both the selecting pack line and the template line. Identity hashes
> cover the expanded values. A template may produce only declarations the compiler already
> accepts, so it adds no semantics and no hidden defaults. Starters for brain, learner,
> evaluation and run (`EXPERIMENTS.md` §5.3) are templates of this kind.

### 12.5 The authoring format (open)

John (11 Dec 2026): "we might find that yaml isn't a good fit anyway as we add more complexity".
Nothing in the design depends on YAML as such. The contract is the **compiled, hashed artifact**:
declaration hashes are taken over resolved values, not text or source locations (§9), so the same
world written in another format would compile to the same identity. Only three things touch the
format today: the parser and its strict DTOs (stage 1, §2), `config_hash`, which fingerprints the
normalised YAML for the cache and is not an identity (§8.2), and diagnostics, which locate errors by
file and line (§6). A different authoring format, or several, could sit behind the parser as long
as each lowers to the same DTOs and keeps located diagnostics.

The planned front end that writes configs (HLD.md §1.1) also lowers the pressure on the format:
most authors would never see it, and the format can favour being a clean, diffable record over
being pleasant to type. Templates (§12.4) and Curriculum as Code (CAC.md) are where the growth in
complexity is expected.

> **Open question for John:** keep YAML, move to another format (for example a typed
> configuration language), or accept several formats that lower to the same DTOs? And should that
> wait until templates and CAC show where YAML starts to strain?

> **John's ruling (12 Dec 2026, CHANGES.md q52):** Keep YAML for now. The DTOs are the contract and the web front end will write most configs, so a format change waits until people hand-author large packs.

> **John's ruling (12 Dec 2026, molecules; fits q52):** molecule libraries are written in YAML
> or similar markup that defines relationships between primitives, and are compiled into
> something fast (PRIMITIVES.md §4). This sits inside q52: the format may change later behind
> the parser, because the DTOs and the expanded artifact are the contract.

---

## 13. Open questions for John (collected)

1. **Decided 12 Dec 2026 (John accepted the lean): everything advisory goes in `check`; `compile` only accepts or refuses.** (CHANGES.md q25) Was: A compile-time advisory channel, or everything advisory in `check` (§6)?
2. **Decided 12 Dec 2026 (John accepted the lean): the cache is keyed by pack content alone, and a run names its level at launch.** (CHANGES.md q35) Was: With one artifact per pack, what keys the cache, and where does a run name its level (§8.3)?
3. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): the compiler, not a source lint, enforces no hidden defaults.** (CHANGES.md q18) Was: Should the compiler, not a source lint, enforce "no hidden defaults" (§11.1, proposal)?
4. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): a tier is a property of each field; operator config may live outside the pack, with every value recorded in the run.** (CHANGES.md q15) Was: Is a tier a property of a family, a field or a file; may operator config live outside the
   pack (§11.2)?
5. **Decided 12 Dec 2026 (John accepted the lean): a random brain set is drawn by a required setting with no default, `per_run` or `per_episode`, and both are built. The draw is seeded and recorded either way. Per run is the easier one to compare.** (CHANGES.md q2) Was: Random brain sets: drawn per run or per episode (§12.1)?
6. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): each agent's reward is computed from its own row; team terms only where declared.** (CHANGES.md q3) Was: Does each brain optimize only its own agents' reward (§12.1)?
7. **Decided 12 Dec 2026 (John accepted the lean): keep YAML for now. The DTOs are the contract and the web front end will write most configs, so a format change waits until people hand-author large packs.** (CHANGES.md q52) Was: Keep YAML as the authoring format, move to another, or accept several that lower to the same
   DTOs (§12.5)?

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
