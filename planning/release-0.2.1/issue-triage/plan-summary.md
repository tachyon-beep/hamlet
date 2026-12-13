# Townlet issue plan

Verified against `main` at `00f971ec92f`. Existing issue coverage and labels come from the supplied snapshots. The review used source inspection, targeted runtime probes and 176 passing tests.

| Action | Issue or new title | Source IDs | Labels | Reason |
| --- | --- | --- | --- | --- |
| create | Require explicit behavior fields in item declarations | OI-01, OI-13 | `enhancement`, `correctness-sprint` | The item fields and their blanket lint exception need the same schema cleanup. |
| create | Document the supported ranks for each substrate | OI-02 | `documentation`, `good first issue` | The README lists the ranges, and the schema reference still omits them. |
| update | #95 | OI-03 | `bug`, `correctness-sprint` | Issue #95 already covers the zero-budget refusal and its upper-bound check is implemented. |
| drop | — | OI-04 | — | Fixed. The limits pass refuses budgets above 64 per scope in `src/townlet/universe/validation/limits.py:74`, with boundary coverage in `tests/test_townlet/unit/universe/test_resource_limits.py:131`. |
| create | Declare clipping and running reward scaling on the learner | OI-05 | `enhancement` | The README identifies this intended learner feature and the target path still has no transform. |
| update | #102 | OI-06, OI-44 | `enhancement`, `ux-sprint` | Issue #102 already lists the missing preflight marker and duplicate-key location. |
| update | #110 | OI-07 | `enhancement`, `vfs-language` | Issue #110 already includes bound clamping in the proposed exception policy. |
| update | #108 | OI-08 | `enhancement`, `correctness-sprint`, `vfs-language` | Issue #108 already asks how to bring held-item state under ordinary variable operations. |
| create | Support shared spatial expressions in levels with different affordances | OI-09 | `enhancement`, `ux-sprint` | The deployment requirement blocks reuse of shared positional expressions in mixed curricula. |
| drop | — | OI-10 | — | Fixed. The command schema refuses `as` on `for_each` in `src/townlet/config/effects_config.py:91`, with parse coverage in `tests/test_townlet/unit/effects/test_effects_dto.py:399`. |
| drop | — | OI-11 | — | Fixed. Compilation explicitly refuses `active_effects` with lifecycle-hook guidance in `src/townlet/effects/compiler.py:343` and `src/townlet/effects/collections.py:30`. |
| create | Add effect capacity to the configuration field reference | OI-12 | `documentation`, `good first issue` | The budget still lacks a field entry and the separate collection claim is obsolete. |
| drop | — | OI-12 | — | The collection vocabulary and target binding are already documented in `docs/config-schemas/effects.md:1177` and `docs/config-schemas/effects.md:1196`. |
| create | Replace blanket linter exceptions in effects code with specific entries | OI-13 | `enhancement`, `correctness-sprint` | The effects exemptions can be audited independently of the item, compiler and exploration ones. |
| create | Replace blanket linter exceptions in compiler code with specific entries | OI-13 | `enhancement`, `correctness-sprint` | Compiler exemptions require a separate review of compile-time APIs. |
| create | Remove stale entries and comments from the no-defaults whitelist | OI-13 | `enhancement`, `good first issue` | Dead entries and obsolete comments can be cleaned up without changing lint coverage or runtime behavior. |
| create | Require explicit adaptive curiosity settings at construction | OI-13, OI-64 | `enhancement`, `correctness-sprint` | The exploration waiver and the adaptive constructor defaults describe the same lint gap. |
| create | Expose authored item identity in item observations | OI-14 | `enhancement`, `ux-sprint` | The item payload carries no type signal when a pack exposes no distinguishing item state. |
| create | Make multi-tick interaction progress available to authored expressions | OI-15 | `enhancement`, `ux-sprint` | The viewer can read progress, but a pack cannot use it as state or observation. |
| create | Define overlap behavior for random item placement | OI-16 | `enhancement`, `ux-sprint` | Random placement and the other placement modes have different occupancy behavior and the author contract is unspecified. |
| create | Remove unused legacy action-label lookup helpers | OI-17 | `enhancement`, `correctness-sprint` | Only tests and examples use these particular helpers and the compiler has a separate label path. |
| create | Give the gradient-noise expression one public name | OI-18 | `enhancement` | Two public names still invoke the same gradient-noise kernel. |
| create | Remove the silent skip for unknown compiled item types | OI-19 | `enhancement`, `correctness-sprint`, `good first issue` | The extra runtime branch suppresses a condition the compiler already rejects. |
| create | Require an explicit generator for prioritized replay sampling | OI-20 | `enhancement`, `correctness-sprint` | The actionable gap is direct prioritized replay sampling through uncaptured global NumPy state. |
| drop | — | OI-20 | — | Uniform replay uses Torch's RNG, whose CPU and CUDA states are captured by the training boundary. See `src/townlet/training/replay_buffer.py:287` and `src/townlet/training/native_rng.py:161`. |
| create | Infer vector widths through expression calls | OI-21 | `enhancement`, `ux-sprint` | One width-inference change covers the statically known vector-producing calls. |
| create | Track format-relevant dependency versions in compiler cache provenance | OI-22 | `enhancement` | The fingerprint omits dependencies on the parse and serialization paths. |
| create | Allow authored predicates to test whether a reference is null | OI-23 | `enhancement`, `ux-sprint` | Testing a reference for null is independent of exposing the acting agent's identity. |
| create | Provide a typed self reference in agent variable expressions | OI-23 | `enhancement`, `ux-sprint` | Self identity needs a context binding and world-local semantics independently of null comparison. |
| create | Freeze expression variables after their world finishes | OI-24 | `bug`, `correctness-sprint` | The evaluator masks errors and history, but valid write-back can still mutate a finished world. |
| drop | — | OI-25 | — | Fixed. Boolean targets refuse both arithmetic compositions in `src/townlet/vfs/vtc.py:715`, with compile coverage in `tests/test_townlet/unit/vfs/test_bool_arithmetic_write.py:37`. |
| drop | — | OI-26 | — | Fixed. Literal initialization is normalized to the declaration type in `src/townlet/config/variables_config.py:183`, with hash parity covered in `tests/test_townlet/unit/vfs/test_initial_value_type_normalisation.py:68`. |
| drop | — | OI-27 | — | The wall-clock compile time is intentional inspection metadata shown as Compiled At, and the project promises repeatable world behavior and identity hashes. See `src/townlet/universe/compilers/metadata.py:60` and `src/townlet/universe/__main__.py:83`. |
| create | Make semantic type meaningful on hidden variables | OI-28 | `enhancement`, `correctness-sprint` | This required field can affect resume identity even when its value has no runtime consumer. |
| create | Reuse entity visibility masks across token publishers | OI-29 | `enhancement` | The entity and companion state publishers can reuse a per-observation visibility result. |
| create | Name the write target in undeclared-variable diagnostics | OI-30 | `bug`, `ux-sprint`, `good first issue` | The write path still uses read-specific wording for an unknown target. |
| create | Use one spelling for enabling no custom actions | OI-31 | `enhancement`, `ux-sprint` | The two documented values give the same enablement behavior. |
| drop | — | OI-32 | — | The current fields express distinct access, observation and initialization contracts, with validators for when they apply. Field count alone gives no required behavior change. See `src/townlet/config/variables_config.py:62` and `src/townlet/config/variables_config.py:103`. |
| create | Use consistent field names for item state profiles | OI-33 | `enhancement`, `ux-sprint` | The same profile concept still has different names across the variable and item schemas. |
| create | Use telemetry_label for transition-write labels | OI-34 | `enhancement`, `ux-sprint` | A telemetry-only field is required on every write even when no custom label is used. |
| drop | — | OI-34 | — | The additional composition modes are implemented and documented; absence in shipped packs does not make them inert. See `src/townlet/vfs/vtc.py:646`, `src/townlet/vfs/vtc.py:2020` and `tests/test_townlet/unit/vfs/test_wp17_s8_rule_fields.py:246`. |
| create | Generate ordinary declarations from reusable authoring recipes | OI-35 | `enhancement`, `ux-sprint` | Issue #109 probes which mechanics are expressible, while this item asks for a reusable generator over proven recipes. |
| drop | — | OI-36 | — | Explicit artifact-version changes are the persisted-format contract, and the loader enforces the version. See `CONTRIBUTING.md:135` and `src/townlet/universe/compiled.py:996`. |
| create | Reuse parsed YAML for the compiler cache fingerprint | OI-36 | `enhancement` | The cache pays for a second YAML parse independently of how the artifact version is maintained. |
| create | Attach severity and help metadata to compiler diagnostics | OI-37 | `enhancement`, `ux-sprint` | Diagnostic metadata is a separate capability from correcting individual report locations. |
| drop | — | OI-37 | — | The raw exceptions cited in token construction include internal invariants, while authored token refusals already carry codes and source locations. See `src/townlet/universe/dto/token_spec.py:1517`, `src/townlet/universe/dto/token_spec.py:1757` and `src/townlet/universe/compilers/observation.py:795`. |
| create | Expose a structured compile result for authoring tools | OI-38 | `enhancement`, `ux-sprint` | The existing Python entry point compiles packs but leaves clients to assemble structured results from exceptions. |
| create | Expose authored schema lookup by declaration family | OI-38 | `enhancement`, `ux-sprint` | Family lookup serves schema discovery independently of compiling a pack. |
| create | Expose legal expression symbols for a pack and authoring context | OI-38 | `enhancement`, `ux-sprint` | Expression symbol discovery depends on the selected pack and read context independently of family schema lookup. |
| create | Add a check for required declaration fields with no behavioral consumer | OI-39 | `enhancement` | The repo has structural no-defaults lint and no check for required fields with no behavioral consumer. |
| create | Remove obsolete version names from compiler configuration types | OI-40 | `enhancement` | The type names and test-only loader preserve the same obsolete version vocabulary. |
| drop | — | OI-40 | — | `dto_wrapper` is an active adapter between the discovered payload and the typed model, with consumers in validation and hashing. See `src/townlet/universe/families.py:161`, `src/townlet/universe/families.py:211` and `src/townlet/universe/families.py:221`. |
| drop | — | OI-41 | — | Fixed. The reference says overflow marks a row as a domain error in `docs/config-schemas/expressions.md:419`, matching `src/townlet/world/expression/evaluator.py:206`. |
| create | Remove the unused checkpoint episode completion path | OI-42 | `enhancement`, `correctness-sprint` | The reason remains in the contract and its only caller path is test-only. |
| create | Use typed accessors for remaining compiler family lookups | OI-43 | `enhancement` | The same typed-family access pattern can remove repeated string lookups and type assertions. |
| create | Support integer scalar variables as expression indices | OI-45 | `enhancement`, `ux-sprint` | The index type exists in expressions but is missing from scalar variable declarations. |
| drop | — | OI-46 | — | RND explicitly distinguishes paced updates from mandatory service of a full queue, and its regression checks that overflow service preserves admitted rows. See `src/townlet/exploration/rnd.py:212`, `src/townlet/exploration/rnd.py:629` and `tests/test_townlet/regressions/bac/test_rnd_service.py:82`. |
| create | Exercise curiosity reward failures after a committed checkpoint | OI-47 | `enhancement`, `correctness-sprint` | The provider-specific cases verify first-episode refusal, while failure after a prior checkpoint is only exercised downstream. |
| create | Expose policy transfer through the training command line | OI-48 | `enhancement`, `ux-sprint` | There is an existing transfer implementation and no supported entry point for authors. |
| create | Anchor recording cleanup to verified directories | OI-49 | `bug`, `correctness-sprint` | Recording cleanup separates containment checks from deletion and must preserve the directory identity. |
| create | Make recording-root admission durable before capture begins | OI-50 | `bug`, `correctness-sprint` | Root history is committed before capture but is not guaranteed durable at that boundary. |
| create | Verify cached declarations against the current pack on cache hits | OI-51 | `enhancement`, `correctness-sprint` | Internal artifact consistency does not establish that its declarations match the current pack. |
| create | Check position tensor dtype before capturing recording frames | OI-52 | `bug`, `correctness-sprint` | The capture boundary erases tensor dtype before the serialized coordinate checks can detect a mismatch. |
| create | Validate the coordinate type of recorded affordance positions | OI-53 | `bug`, `correctness-sprint`, `good first issue` | The payload layout still bypasses the strict coordinate-type check applied to metadata and frame positions. |
| drop | — | OI-54 | — | Fixed. Continuous frames and affordance positions are checked against float32 arena bounds in `src/townlet/recording/data_structures.py:350`, with coverage in `tests/test_townlet/unit/recording/test_data_structures.py:399`. |
| create | Require integer zero for aspatial recording rank | OI-55 | `bug`, `correctness-sprint`, `good first issue` | A direct validation probe confirms that false is normalized to rank zero. |
| create | Ignore zero-count random and grid item rules in reachability checks | OI-56 | `bug`, `correctness-sprint`, `good first issue` | The capacity-free case cannot place an item and still triggers a compile refusal. |
| create | Hide live checkpoint progress while the viewer plays a replay | OI-57 | `bug`, `ux-sprint` | The open bug is stale live data while replay is active, separate from the closed issues about returning to live mode. |
| create | Test that curriculum-disabled movement stays masked | OI-58 | `enhancement`, `correctness-sprint`, `good first issue` | The existing test never exercises a curriculum-disabled move that geometry would allow. |
| create | Make adaptive curiosity annealing aware of declared success | OI-59 | `enhancement` | Adaptive annealing has its own threshold policy and checkpointed history. |
| create | Report declared terminal outcomes in curriculum completion metrics | OI-59 | `enhancement` | Curriculum telemetry needs its own outcome metric independently of the curiosity policy. |
| drop | — | OI-60 | — | The terminal contract explicitly compares actual float32 meter values and documents the one-tick drift case. See `docs/config-schemas/terminals.md:35`, `src/townlet/vfs/vtc.py:667` and `src/townlet/vfs/storage_dtype.py:52`. |
| drop | — | OI-61 | — | The terminal guide already explains the missing item binding and the item-hook workaround, and the drive reference lists the same read restriction. See `docs/config-schemas/terminals.md:25` and `docs/config-schemas/drive.md:149`. |
| create | Define and measure novelty scaling across ICM and RND | OI-62 | `enhancement` | The scaling difference is present in code and its magnitude is unmeasured. |
| create | Reject unsupported versions in actions, environment and experiment declarations | OI-63 | `bug`, `correctness-sprint`, `good first issue` | The three declarations accept unsupported version strings through the same validation gap. |

## Action counts

- Create 53
- Update 4
- Drop 18

75 actions cover 64 distinct source IDs. The seven expected fixes are confirmed and dropped. All four update targets are open in the snapshot.

## Merges

- **OI-01 + OI-13 → Require explicit behavior fields in item declarations.** The item fields and their blanket lint exception need the same schema cleanup.
- **OI-06 + OI-44 → #102.** Issue #102 already lists the missing preflight marker and duplicate-key location.
- **OI-13 + OI-64 → Require explicit adaptive curiosity settings at construction.** The exploration waiver and the adaptive constructor defaults describe the same lint gap.

## Splits

- **OI-12** → “Add effect capacity to the configuration field reference” and a drop. The budget needs a field entry. The loop vocabulary already has its own section.
- **OI-13** → “Require explicit behavior fields in item declarations”, “Replace blanket linter exceptions in effects code with specific entries”, “Replace blanket linter exceptions in compiler code with specific entries”, “Remove stale entries and comments from the no-defaults whitelist”, and “Require explicit adaptive curiosity settings at construction”. Item, effects, compiler and exploration exemptions affect different interfaces and can be tightened independently. Dead whitelist entries and comments are a separate cleanup.
- **OI-20** → “Require an explicit generator for prioritized replay sampling” and a drop. Direct prioritized replay uses uncaptured NumPy state. Uniform replay uses Torch state captured by the training boundary.
- **OI-23** → “Allow authored predicates to test whether a reference is null” and “Provide a typed self reference in agent variable expressions”. Null comparison is a type-system change. Self identity requires a context binding.
- **OI-34** → “Use telemetry_label for transition-write labels” and a drop. Label fields can be consolidated without changing the implemented write compositions.
- **OI-36** → “Reuse parsed YAML for the compiler cache fingerprint” and a drop. Reusing parsed input addresses repeated parsing. Persisted schema versioning is a separate format contract.
- **OI-37** → “Attach severity and help metadata to compiler diagnostics” and a drop. New diagnostic metadata serves tooling. Bare internal token exceptions alone provide no evidence of an unlocated author error.
- **OI-38** → “Expose a structured compile result for authoring tools”, “Expose authored schema lookup by declaration family”, and “Expose legal expression symbols for a pack and authoring context”. Compile results, declaration schemas and context-specific symbols are independently usable queries.
- **OI-40** → “Remove obsolete version names from compiler configuration types” and a drop. The naming cleanup can remove the test-only loader. The wrapper adapter still serves real schema and hashing paths.
- **OI-59** → “Make adaptive curiosity annealing aware of declared success” and “Report declared terminal outcomes in curriculum completion metrics”. Curiosity annealing is a policy decision with checkpointed history. Curriculum progress is a separate telemetry contract.

## Coverage check

- All 64 expected IDs appear.
- Repeated IDs correspond to the 10 splits above.
- Missing IDs — none.
