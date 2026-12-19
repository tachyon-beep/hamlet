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
The `rules` declaration schedules writes to `global`, `agent` and `affordance` variables.
A meter is an `agent` variable. Each rule declares its phase, priority, condition and
writes. Every write declares every field in the [field reference](#field-reference).
Use explicit `null` values to request the documented derivations. The compiler
derives the rule's reads from its expressions and conditions.

**Reading Strategy**:
- **Quick Reference**: "Field Reference" below
- **Examples**: `docs/architecture/VFS.md` §6.5 (every `rules` example there, and the one below, is compiled and stepped in a scratch copy of `configs/default_curriculum` by `tests/test_townlet/unit/config/test_vfs_doc_transition_rule_examples.py`, which checks that each write moves its target)

**Related Documents**:
- `docs/architecture/VFS.md` §6.3 (write semantics) and §6.5 (transition rules)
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

The compiler lowers the effective rules into `VTCTransitionSchedule.transition_rule_program`.
Checkpoint identity covers the compiled behavior, including the resolved phases and
priorities and the parsed expressions and conditions. Equivalent expressions have the same
identity. Diagnostic labels and the list of reads derived from the expressions are excluded.

## File Structure

```yaml
rules:
  version: "1.0"            # required, literal
  rules:                    # required list (may be empty, but say so explicitly)
    - id: "seen_stealing_damages_reputation"
      phase: "after_effects"
      priority: null                   # use the rule index
      condition: "was_observed and chosen_action == STEAL"   # or null
      writes:
        - variable_id: "public_reputation"
          expression: "-0.15"
          composition: "additive_delta"
          condition: null                # combined (AND) with the rule condition when set
          clamp: null                    # or [low, high]; see "Writes that share a target"
          phase: null                  # inherit the rule phase
          priority: null               # rule priority plus the write index
          telemetry_label: "reputation_delta"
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
| `id` | yes | Unique across fragments of one declaration. |
| `phase` | yes | A transition phase such as `after_effects`. Writes to bounded variables must run by `clamp_and_validate`. |
| `condition` | yes, nullable | A boolean gate. Use `null` for an unconditional rule. |
| `writes` | yes | At least one write. |
| `priority` | yes, nullable | A nonnegative signed 64-bit integer. `null` uses the rule's zero-based index in declaration order. |

### Write (`writes[]`)

| Field | Required | Meaning |
|---|---|---|
| `variable_id` | yes | A declared VFS variable by its bare id. |
| `expression` | yes | Value to compose. For `additive_delta` supply the amount to add. |
| `composition` | yes | `overwrite`, `additive_delta`, `multiplicative_modifier`, `min`, `max` or `priority_write`. Occupancy claims are action-only. On a `bool` target `min` and `max` act as `and` and `or`. Additive and multiplicative writes to a `bool` fail compilation. |
| `condition` | yes, nullable | An extra gate combined with the rule condition using `and`. Use `null` for no extra gate. |
| `clamp` | yes, nullable | Inclusive post-write bounds `[low, high]` or `null` for no clamp. Refused on boolean and reference targets, and on a shared additive write. |
| `phase` | yes, nullable | Override the rule phase or write `null` to inherit it. |
| `priority` | yes, nullable | A nonnegative signed 64-bit integer or `null` for the rule's effective priority plus this write's zero-based index. The sum must fit the same range. |
| `telemetry_label` | yes, nullable | A nonempty name for diagnostics. `null` derives `rule_id:variable_id`. |

Booleans, strings and floating-point values cannot declare a priority.
For example, a rule with `priority: 5` gives its first two writes priorities 5 and 6
when both writes request derivation. If both writes must share priority 5, set
`priority: 5` on each write.

**Upgrading to 0.2.1.** Use `overwrite` for a plain store. The old `clamp` and
`last_write_wins` composition names are rejected. Retain any `clamp: [low, high]`
field on that write. Remove `effect` and keep an existing `telemetry_label`.
For a write formerly labelled only by `effect: spent` on rule `pay`, use
`telemetry_label: "pay:spent"` to retain its diagnostic name.

### Writes that share a target

Every rule and action write of one phase reads the state as the phase began, and the phase
commits once: the writes compose on each target, then each bounded target is held to its
declared `bounds`, once.

- **`additive_delta` writes always compose.** The deltas that fire on one element are added to
  the phase-entry value in ascending order of value, never in declaration order, so the result
  depends only on the entry value and the set of deltas: reordering or renaming the rules cannot
  move it, to the bit. When another write shares its target and phase, use `clamp: null`.
  Applying a clamp between deltas would make the sum depend on their order. To limit the
  total, declare `bounds` on the variable.
- **Every other pair is order-dependent and refuses at compile** unless each write has
  a numeric `priority` on the rule or the write. A pair of `null` values requests
  derivation and does not authorize an order-dependent store. Action writes always
  have numeric priorities. That covers two
  `overwrite`s (and the other storing compositions), `overwrite` with `additive_delta`,
  `multiplicative_modifier` with `additive_delta`, `min` with `max`, and `min` or `max` with
  `additive_delta`. The refusal names both writes with their `file:line`:

  > rules `a` (rules.yaml:4) and `b` (rules.yaml:12) both store `energy` in `after_movement`.
  > They read one snapshot, so if both fire, `b` replaces `a` and `a`'s change is lost. Use
  > `additive_delta` with value `-c`, or give each a numeric `priority`.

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
- `interacted("NAME")` and `completed("NAME")` report a successful interaction
  and its completion. [`interaction_progress("NAME")`](variables.md#observe-an-unfinished-interaction)
  gives the fraction already spent on an unfinished interaction. An undeployed
  affordance gives false for both predicates and zero for progress. Call these
  functions at `resolve_affordance_access_and_occupancy` or later. The compiler
  refuses a direct call in an earlier phase.

Each function returns one result per agent. A rule writing an agent variable
can use it directly. For a global variable use an [agent reduction](variables.md#agent-reductions)
such as `sum_over(interaction_progress("SLEEP"), where: true, empty: 0.0)`.
An affordance target cannot read these functions.

## Failure modes (by design)

- Unknown/typo'd key anywhere → load error naming the key (`extra="forbid"`), with the
  declaration's `file:line`.
- **`reads:` on a rule** → load error (`[LOAD_ERROR] Invalid rules declaration
  (...reads): Extra inputs are not permitted`). Reads are derived; there is nothing to author.
- **`kind:` on a rule** → the same load error. There is one rule family.
- **A `social_residue:` document** (the old family name) → `[DECLARATION_UNKNOWN] Unknown
  declaration fields: ['social_residue', 'version']` at the document's `file:line`. It is not
  an alias.
- Omitting a required nullable key fails at load. Use `null` as described in the field reference.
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
