# enabled_actions Configuration

> ⚠️ **Restored to the live tree 2026-08-26 — correct on action composition, wrong about WHERE the vocabulary lives.**
>
> Cited by `CLAUDE.md` §"Action Space" and `docs/architecture/STRATA.md` §6 as the reference for
> enabled actions and action labels.
>
> **Action vocabulary is pack-scoped.** `configs/default_curriculum/actions.yaml` is a
> conventional transport example; the compiler discovers its `actions:` declaration by
> content. All levels share that vocabulary. A separate global config directory is not a
> semantic authority.
>
> **Do not quote a per-substrate action count from this file.** The action space is *composed* —
> substrate movement actions (a function of substrate type *and* declared parameters such as
> `diagonals`), then `INTERACT`, then custom actions in authored order, then item actions
> (`docs/architecture/STRATA.md` §6). `WAIT` exists only as a custom action; nothing sits at a fixed
> `[-2]`/`[-1]` (corrected 2026-11-01). Ask the compiled artifact.


**Purpose**: Control which actions from global vocabulary are available in this config.

**Location**: The required level-scope `curriculum:` declaration → `curriculum.enabled_actions`.
`curriculum.yaml` and pack-scope `actions.yaml` are conventions; keep their existing wrappers in
arbitrarily named nested `.yaml`/`.yml` documents. See [declaration discovery](declarations.md).
Ruling q46 (12 Dec 2026) folds the `curriculum` declaration into one `level.yaml` per level, with
vision and clock facts as defines (q62); `enabled_actions` then lives there *(not built yet:
every level still declares `curriculum`)*.

**Pattern**: All curriculum levels share the same action vocabulary (same `action_dim`).
Disabled actions are masked out at runtime but still occupy action IDs.
The field is **required** (No-Defaults; `AuthoredCurriculumRoot.enabled_actions` has no default, and
omitting it is a parse error). What it does (`ActionCompiler.build_action_space_metadata`):

- `enabled_actions: null` enables no custom actions and leaves substrate and item actions
  unfiltered.
- `enabled_actions: {custom: [...]}` naming only custom actions enables exactly those custom
  actions and leaves substrate and item actions unfiltered. `custom` is required inside the
  block. `custom: []` behaves the same as `null`.
- a list naming any action outside the custom vocabulary (`UP`, `INTERACT`, `GET`, ...) — the
  list is then the **complete** enabled set for the level over every action source; everything
  it does not name is disabled.

Every custom action must declare a quoted boolean `when` expression. An enabled
action is legal in a world only when the expression holds in that world's
pre-action state. For example, `when: "gold >= price"` can read an agent variable
and a global variable, or a meter by its bare id (`energy`). Use `when: "true"` if the
action has no condition. Omitting the field, using a non-boolean expression, or
reading an unknown name is an error. A masked custom action cannot run its writes.

Every custom action also declares `commands`, a command list (`[]` for none) in the grammar of
[effects](effects.md) and affordance interactions: `modify`, `let`, `spawn_effect`, `spawn_item`,
`sample`, `if`, `for_each`, `switch`, `parallel` and `delay`. It runs in the movement step, in
each world where the action was taken while live and legal, and commits there as one unit: its
commands read what the earlier ones wrote, and bounded variables are clamped once when the list
ends. `target` names the acting agent; `self` names nothing. The action's `writes` are a separate
unit at their declared phase; a write in a phase after the movement step reads the committed
list's result. A `delay` block in the list runs at its due tick, or is dropped if the episode ends
or the agent dies first ([delayed work](effects.md#delayed-work)).

```yaml
# doc-guard: skip
custom_actions:
  - name: EAT
    when: "apples > 0"
    description: "Eat an apple"
    writes: []
    commands:
      - modify: apples
        value: "apples - 1"
      - spawn_effect: sated
        target: target
        intensity: 1.0
```

**`commands` or `writes`?** Use `commands` for what the action does at once, in order: a step
that reads the one before it, a `spawn_effect`, `spawn_item`, `sample` or `delay`, or anything
that should be committed before the phase's rules run. Use `writes` for a change that belongs to
a phase and should compose with the other writes there: each reads the phase's entry snapshot, and
all of them, rules included, combine by their compositions before one clamp. Do not target one
variable both ways in one action. The two are separate commit units, so the `writes` overwrite or
add to what the `commands` already committed. `python -m townlet.universe check` reports an
action that does this.

A `when` may not call a random draw (`uniform`, `normal_dist`): the compiler refuses it and names the
fix, which is to declare the drawn quantity as a global or agent expression variable and read it by
name. An affordance's `available_when` may draw, because it reads what that affordance's commands
read. Either way the mask and the step read the same value: draws are keyed by tick, and legality is
evaluated before the tick advances.

The compiler refuses a level with no potentially legal action, such as an
aspatial level whose only enabled actions have `when: "false"`. A live world
that runs out of legal actions raises `NoLegalActionError`. The compiler's
`check` command reports reached dead ends as findings.

(Corrected 2026-11-01: this page used to say the field could be omitted, that `null` enabled
"the entire vocabulary", and that an empty list disabled every action. None of the three
matched the compiler.)

## Example

### Pack-scope vocabulary (`actions:` declaration)

```yaml
# doc-guard: skip
custom_actions:
  - name: "WAIT"
    description: "Do nothing this tick"
    when: "true"
  - name: "BUY"
    description: "Buy one unit at the current price"
    when: "gold >= price"
  - name: "TELEPORT_HOME"
    description: "Return home"
    when: "true"
  - name: "SPRINT"
    description: "Sprint when there is enough energy"
    when: "energy >= 0.5"
```

On a Grid2D substrate without diagonals that is four movement actions, INTERACT and
these four custom actions. Ask the compiled `level.action_metadata` for ids and counts.

### Occupancy writes (affordance contention)

A custom action in the pack's `actions.yaml` may bind an affordance and declare
VFS transition writes. Claim compositions (`claim_if_free`, `capacity_claim`)
target the bound affordance's registry row and resolve contention
deterministically in `resolve_affordance_access_and_occupancy` during
`env.step`:

```yaml
custom_actions:
  - name: "CLAIM_BED"
    description: "Claim the bed if it is free"
    when: "true"
    source_affordance: "SLEEP"        # must name a declared affordance
    writes:
      - variable_id: "occupied_by"    # affordance-scoped VFS variable
        expression: "agent_id"
        condition: null
        composition: "claim_if_free"
        phase: "resolve_affordance_access_and_occupancy"
        priority: 0
        clamp: null
        telemetry_label: "claim_bed_occupancy"
```

To use this action, include `CLAIM_BED` in the level’s `curriculum.enabled_actions.custom` list.

Compile-time guarantees: a claim write without `source_affordance` is rejected
at parse; an unknown affordance name or unknown write target is rejected at
compile. See `docs/architecture/VFS.md` §6.4 for the contention semantics.

Today a world has one agent, so a claim never contends: each world's claimant takes its own
world's row (`src/townlet/vfs/vtc.py:1224-1279`). Ruling q38: when several agents in one world
act on one thing in the same step, a declared tie-break decides, seeded and recorded, rather
than an implicit "first valid claimant" or slot order *(not built yet: it comes with several
agents per world, step B)*.

### Default curriculum (excerpts)

Every level enables the pack's one custom action, WAIT.

```yaml
curriculum:
  enabled_actions: {custom: [WAIT]}
```

Action IDs and counts come from compiled metadata. Matching counts alone do
not permit resume or transfer. Resume checks the curriculum and other identity
hashes, and token transfer applies its own compatibility rules.

## Implementation

**Phase 1 (Current)**: No formal DTO validation. Configs manually specify enabled_actions.

**Phase 2 (TASK-004A)**: TrainingConfig Pydantic DTO validates `enabled_actions` (duplicates, empty entries) and the
compiler validates names against the global vocabulary.

## Best Practices

1. **Define the pack-scope action vocabulary first** (`actions:` declaration)
2. **Freeze vocabulary** before training starts (adding actions breaks checkpoint transfer)
3. **Enable progressively** across curriculum (L0 → L1 → L2 adds more actions)
4. **Test action_dim** matches across all configs (use integration tests)
5. **Document disabled actions** in comments (explain why not enabled yet)

## Validation (Future - TASK-004A)

TrainingConfig + Stage 1 validation enforce:
- Entries are non-empty, deduplicated strings (trimmed automatically)
- All listed names must exist in the combined substrate + pack-scope action vocabulary
- Compiler raises `[UAC-ACT-001]` with file/line context when a name is invalid

## Migration Checklist

1. Add an explicit `enabled_actions` field under each level's `curriculum:` declaration (see `configs/default_curriculum/levels/L0_0_minimal/curriculum.yaml`).
2. Keep the list ordered and documented (comments explain why certain custom actions stay disabled).
3. Run `uv run pytest tests/test_townlet/unit/universe/test_raw_configs.py` to ensure Stage 1 sees the new mask and that action metadata reflects the intended unlocks.
