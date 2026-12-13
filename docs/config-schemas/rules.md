# `rules` declaration

> ✅ **Re-cut 2026-10-31.** The family was `social_residue`; the rule
> carried a required `reads` list the compiler never checked and a three-valued `kind` that
> changed only a telemetry label. All three are gone: a rule's reads are **derived from its
> expression and condition**, a rule has no kind, and the family is named for what it is — the
> general declarative per-tick VFS dynamic. The old spellings fail at parse (see "Failure modes").
>
> One caveat, not a defect: the example variables `public_reputation`, `was_observed` and
> `chosen_action` are **not declared in any shipped pack**. Read them as illustrative names,
> and declare your own before copying an example. There is no `pair` scope (S1: the batch is N
> independent single-agent worlds), so no rule relates two agents.

---
## AI-Friendly Frontmatter

**Purpose**: Declarative per-tick transition rules — condition-gated writes to VFS variables — compiled into the VTC transition schedule

**When to Read**: Authoring any "state changes every tick when ..." mechanic — decay, accumulation, social traces (trust damage, reputation, sanctions), wear — or debugging why a rule does or does not fire

**AI-Friendly Summary**:
The `rules` declaration (conventionally `<config_pack>/rules.yaml`, or `levels/<level>/rules.yaml` for one level) is the authoring surface for VTC transition rules. Each rule declares a `phase`, an optional `condition`, and one or more writes to `global`, `agent` or `affordance` VFS variables (a meter is an `agent` variable), executed by `env.step` at the declared phase (canonically `after_effects`). The declaration is validated at load by a no-defaults DTO (`townlet.config.rules_config.RulesConfig`, `extra="forbid"`): unknown or typo'd keys fail at parse, and the behavioural fields `condition`, `clamp`, `effect` must be set explicitly (`null` included). What a rule reads is derived from its ASTs at compile (`CompiledVTCTransitionRule.reads`); masking follows the target variable's declared scope, never an authored annotation; telemetry identifies a rule by its `id`.

**Reading Strategy**:
- **Quick Reference**: "Field Reference" below
- **Examples**: `docs/architecture/VFS.md` §6.5 (every `rules` example there, and the one below, is compiled and stepped in a scratch copy of `configs/default_curriculum` by `tests/test_townlet/unit/config/test_vfs_doc_transition_rule_examples.py`, which checks that each write moves its target)

**Related Documents**:
- `docs/architecture/VFS.md` §6.3 (write semantics) and §6.5 (transition rules, the `effect` label)
- `docs/config-schemas/variables.md` - VFS variable scopes (`global`, `agent`, `affordance`) and the phase order
- `docs/config-schemas/expressions.md` - expression language used by `condition` / `expression`

---

**Scope**: Optional level family with a pack default. A pack-scope declaration applies to every
level that does not declare its own; a level's declaration (under `levels/<level>/`) replaces the
pack's whole, with no key or rule merge. It is recognized by its wrapper — a document whose root
carries the `rules` key — so the filename is transport; rule IDs are unique across fragments in
the scope, not merely within a file. The former `transition_rules` wrapper is an unknown
declaration and refuses at load.
See [declaration discovery](declarations.md).

**Schema**: `townlet.config.rules_config.RulesConfig`

**Compiled by**: `UniverseCompiler` → `compile_vtc_transition_rules` → `VTCTransitionSchedule.transition_rule_program`, executed by `VTCTransitionRunner` at each rule's phase inside `env.step`. The compiled program participates in `transition_graph_hash` (and therefore `vfs_hash`) and in the level's `rules_hash`, which gates resume, so adding or editing a rule changes checkpoint provenance. The hash is over the rule's declared fields with `expression` and `condition` as canonical ASTs: a respelling that parses identically is the same rule; the derived `reads` are not hashed because the ASTs already are.

## File Structure

```yaml
rules:
  version: "1.0"            # required, literal
  rules:                    # required list (may be empty, but say so explicitly)
    - id: "seen_stealing_damages_reputation"
      phase: "after_effects"
      condition: "was_observed and chosen_action == STEAL"   # or null
      writes:
        - variable_id: "public_reputation"
          expression: "-0.15"
          composition: "additive_delta"
          condition: null                # combined (AND) with the rule condition when set
          clamp: null                    # or [low, high]; see "Writes that share a target"
          effect: "reputation_delta"     # effect label, or null
```

The compiler derives this rule's reads as `("chosen_action", "was_observed")` — the
variables its condition names (the expression is a literal). A rule reads a variable, a meter
included, by its bare id (one spelling per reference; a write's `variable_id`
names a meter by its id too, and a write to a bounded variable commits exactly as an action
write does: masked by its world's activity, clamped by the write's `clamp`, then held to the
variable's declared `bounds` when its phase commits, so no later phase, cascade or effect reads
it out of bounds; `clamp_and_validate` re-asserts the bounds at the end of the transition). The
phase's action writes and rules are one commit: they all read the state as the phase began
(see [Writes that share a target](#writes-that-share-a-target)). Reads resolve to storage names through the
one resolver, an old spelling (`bar.x`, `vfs.x`, `self.vfs.x`, `target.bar.m`)
refuses naming the one to write, and an expression naming nothing declared refuses, so a rule
cannot claim to read what does not exist.
When a rule reads an *expression* variable, the compiler inlines that variable's expression
into the rule's AST first, so the derived reads name the **stored** state the rule
actually reads — a condition `scaled_public > 0.0` over `scaled_public: public_state *
immutable_scale` derives `("immutable_scale", "public_state")`, not `("scaled_public",)`.

## Field Reference

### Rule (`rules[]`)

| field | required | notes |
|---|---|---|
| `id` | yes | unique across the fragments of one `rules` declaration; the telemetry label is `id:effect` (or `id:variable_id` when `effect` is null) |
| `phase` | yes | canonically `after_effects`; writes inherit it; any phase in the closed graph is admitted, except that a write to a bounded variable (a meter, or any `bounds: [low, high]` variable) must run at `clamp_and_validate` or earlier (it is held to its bounds at its phase commit, and the end-of-transition bounds invariant runs there) |
| `condition` | yes, nullable | rule-level gate; `null` = unconditional |
| `writes` | yes, non-empty | see below |
| `priority` | no (computed) | orders writes that share a target and phase; when omitted the compiled order is declaration order, but a pair whose result depends on order refuses unless both author one (see below) |

### Write (`writes[]`)

| field | required | notes |
|---|---|---|
| `variable_id` | yes | a declared VFS variable, a meter included, by its bare id (compile-time checked) |
| `expression` | yes | `additive_delta` expressions are deltas, not post-update values |
| `composition` | yes | `WriteSpec`'s vocabulary minus the action-only occupancy claims: `overwrite`, `additive_delta`, `multiplicative_modifier`, `min`, `max`, `clamp`, `priority_write`, `last_write_wins`; `claim_if_free`/`capacity_claim` fail at parse. On a `bool` target `additive_delta` and `multiplicative_modifier` are refused at compile (`[VTC-WRITE-TYPE]`); `min` and `max` act as `and` and `or` |
| `condition` | yes, nullable | ANDed with the rule condition |
| `clamp` | yes, nullable | `[low, high]` post-write bounds; refused on a `bool` or reference target, which has no numeric value to bound, and on an `additive_delta` that shares its target and phase with another write |
| `effect` | yes, nullable | vocabulary label (see VFS.md §6.5); used in the derived telemetry label |
| `phase`, `priority`, `telemetry_label` | no (computed) | derived from the rule when omitted |

> **Parsed but never run (ruling q25, 12 Dec 2026: to be cut).** Three things above parse and
> change no behaviour. The `clamp` and `last_write_wins` compositions store the expression's
> value exactly as `overwrite` does (`src/townlet/vfs/vtc.py:646`); the per-write `clamp:` field
> is a different thing and does bound the write. The `effect` label feeds only the derived
> telemetry label, which appears in error text. Ruling q25 refuses or cuts such surface; until
> that lands, use `overwrite` and treat `effect` as a comment. The derived `phase`, `priority`
> and `telemetry_label` are hidden defaults that ruling q18 removes (not built yet).

### Writes that share a target

Every rule and action write of one phase reads the state as the phase began, and the phase
commits once: the writes compose on each target, then each bounded target is held to its
declared `bounds`, once.

- **`additive_delta` writes always compose.** The deltas that fire on one element are added to
  the phase-entry value in ascending order of value, never in declaration order, so the result
  depends only on the entry value and the set of deltas: reordering or renaming the rules cannot
  move it, to the bit. Such a write may not carry its own `clamp:` when another write shares
  its target and phase (a clamp between deltas would make the sum depend on their order);
  declare `bounds` on the variable instead.
- **Every other pair is order-dependent and refuses at compile** unless each write authors
  `priority` (on the rule or the write; an action write always does). That covers two
  `overwrite`s (and the other storing compositions), `overwrite` with `additive_delta`,
  `multiplicative_modifier` with `additive_delta`, `min` with `max`, and `min` or `max` with
  `additive_delta`. The refusal names both writes with their `file:line`:

  > rules `a` (rules.yaml:4) and `b` (rules.yaml:12) both store `energy` in `after_movement`.
  > They read one snapshot, so if both fire, `b` replaces `a` and `a`'s change is lost. Use
  > `additive_delta` with value `-c`, or give each a `priority`.

  With priorities the writes compose in ascending `priority`, action writes before rules on a
  tie, then in declaration order. Writes of two different actions never both fire, so they
  never conflict.

The demonstration pack (`configs/default_curriculum/rules.yaml`) writes each meter's per-tick
drain and recovery as `additive_delta` writes of `tick` rules, one rule per drain or recovery,
so an authored drain on that meter in `tick` composes with them.

### What a rule reads

A rule reads what an action write reads (variables, meters included, by their declared scope,
`agent_id`, random draws), plus this step's actions and interactions:

- `acted("NAME")` is true in a world whose chosen action this step was `NAME`, where the
  world was live on entry and `NAME` was legal at entry (the step-entry action mask). An
  action chosen while illegal does not count. `NAME` must be an action of the level's
  action space; any other name is refused at compile, listing the actions.
- `interacted("NAME")` and `completed("NAME")` read this step's interaction with the named
  affordance; on a level that does not deploy it (`curriculum.enabled_affordances`) they compile
  and read false. Interactions resolve at `resolve_affordance_access_and_occupancy`, so a rule at
  an earlier phase reads none of this step's.

These functions are agent-shaped, one value per world's agent: a rule writing a `global` or
`affordance`-scope variable cannot read them (the shape check refuses it at compile).

## Failure modes (by design)

- Unknown/typo'd key anywhere → load error naming the key (`extra="forbid"`), with the
  declaration's `file:line`.
- **`reads:` on a rule** → load error (`[LOAD_ERROR] Invalid rules declaration
  (...reads): Extra inputs are not permitted`). Reads are derived; there is nothing to author.
- **`kind:` on a rule** → the same load error. There is one rule family.
- **A `social_residue:` document** (the old family name) → `[DECLARATION_UNKNOWN] Unknown
  declaration fields: ['social_residue', 'version']` at the document's `file:line`. It is not
  an alias.
- Omitting `condition`/`clamp`/`effect` → load error; write `null` to mean "none".
- `variable_id` naming no declared variable → compile error (`UAC-STATIC-WRITE`, "... names no
  variable or item state a transition write or rule can read"), at the rule's `file:line`.
- An expression or condition naming an undeclared variable → compile error (`VTC-WRITE-TYPE`,
  unknown identifier).
- The removed write-level `target` role annotation and `scope` masking annotation → load
  error as unknown keys. A write is masked by its target's declared scope: every scope has
  one row (or, for `affordance`, one row per affordance) per world, and a world's rows are
  written while that world's agent is active (S1).
- An expression or condition whose shape does not fit the target scope → compile error
  (`VTC-WRITE-TYPE`; rules in [variables.md](variables.md#transition-phases-and-evaluation-order)).
- A write to a variable that carries an `expression` → compile error (`UAC-STATIC-WRITE`),
  naming both the write and the declaration.
- `evaluate_terminal_conditions` → unknown phase (`UAC-STATIC-WRITE`). Schedule
  the write at `clamp_and_validate` or earlier. The allowed names are listed in
  [transition phases and evaluation order](variables.md#transition-phases-and-evaluation-order).
- A `clamp` on a `bool`, `agent_ref`, `item_ref`, `affordance_ref` or `effect_ref` target →
  compile error (`VTC-WRITE-TYPE`): a clamp bounds a number, and a reference's number is a row.
- A value that reads state (a variable, a meter, `agent_id`) written into a vector or tensor
  target → compile error (`VTC-WRITE-TYPE`): it would spread one number over every element
  implicitly. A constant fills every element; action writes follow the same rule.
