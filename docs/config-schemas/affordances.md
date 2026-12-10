# Affordances Configuration

> ⛔ **Restored to the live tree 2026-08-26 — this document describes a schema that IS NOT WIRED. Nothing here parses as written.**
>
> Verified 2026-08-26. The real DTO is `AffordanceParamConfig`
> (`src/townlet/config/affordances_v2_config.py`) and its **complete** field set is:
>
> `available_when` · `costs` · `costs_per_tick` · `duration_ticks` · `interaction_type` ·
> `interactions` · `name` · `opening_hours` · `requires`
>
> Because the DTO uses `ConfigDict(extra="forbid")`, **every key this doc documents that is not
> in that list is refused at parse time.** In particular:
>
> - **`id:` is not a field — the identity field is `name:`.**
> - **`effect_pipeline:` is not a field — the real key is `interactions:`.**
> - **`capabilities:` is not a field.** `src/townlet/config/capability_config.py` (six
>   Capability DTOs that nothing imported) was deleted on 2026-10-24; a `capabilities:` key
>   refuses as an extra field. `hamlet-6b24c0bd83` also notes that `effects.md` Example 8
>   documents an affordance-scope `on_cooldown` pattern with no runtime gate consulting it.
> - **The error strings and codes quoted here are invented.** `UAC-VAL-010` and `UAC-VAL-012`
>   do not exist in `src/`. Do not search for them.
>
> Tracked as `hamlet-8c2da322aa`. Use `configs/default_curriculum/levels/*/affordances.yaml` as
> the working reference until this
> is rewritten.


## Interaction selection

Each world can use one affordance per INTERACT. If several share a position, the first eligible, affordable entry whose `requires` holds, in the level’s affordance declaration order, receives the action. Opening hours apply when temporal mechanics are active. Costs, effects, progress and the reported interaction all refer to that entry.

Each affordance also requires a quoted boolean `requires` expression, such as
`requires: "money >= 0.75"`. It reads what `available_when` reads, but it is checked
when the interaction resolves (after INTERACT's base cost and any rule scheduled before
`resolve_affordance_access_and_occupancy`), against the state at that moment, and it never
masks INTERACT. Where it is false the interaction does not happen at that affordance: the
world's interaction slot stays unset and the next co-located affordance resolves, exactly as
when a cost cannot be paid. Use `requires: "true"` for no requirement.

Each affordance requires a quoted boolean `available_when` expression, such as
`available_when: "stock >= 1"`. It is checked against the same read namespace
as that affordance's commands, including agent and global variables (meters
included, by bare id), but not affordance-scoped variables or bound item state.
INTERACT requires standing on a deployed affordance whose schedule and
predicate both allow it in the pre-action state. Without a clock, only the
predicate restricts availability at that position. Use `available_when: "true"`
for no predicate restriction. Unknown names and non-boolean results are
refused at compile time.

The affordance token still carries only the static opening-hours schedule,
not an “open now” feature. Agents can infer the predicate's contribution from
its inputs when those inputs are exposed in the observation.

Opening hours require both `stratum.temporal_support: enabled` and
`curriculum.active_temporal: true`, with a 24-tick day. Enabling hours without those
temporal settings is refused at the affordance with `[AFFORDANCE_OPENING_HOURS_WITHOUT_CLOCK]`.
Set `opening_hours.enabled: false` on levels without a clock to make the affordance available
at all hours, subject to its other eligibility checks.

## Declaration scope

Each level requires an `affordances:` declaration, conventionally in
`levels/<level>/affordances.yaml`. Filenames and additional subfolders are transport;
fragments keep authored list order and duplicate affordance names fail with both actual source
locations. Spatial placement belongs to the level’s [arena declaration](declarations.md#level-arenas).
See [declaration discovery](declarations.md). This changes loading, not the unsupported
capability vocabulary described in the dated warning above.

## Interaction stages and modulations

In the live schema, `interactions` is a mapping from stage names to command lists.
An `instant` affordance executes `on_start`. A `multi_tick` affordance executes
`per_tick` during progress and `on_completion` on completion. The compiler refuses
unknown stage keys, even when their lists are empty, and refuses non-empty commands
for a stage the selected interaction type cannot reach.

The level's `affordances.modulations` list declares how meters change affordance
effectiveness. Each entry's `bar` must be a meter in the level's `bars` declaration,
and its `affordances` must be names from this level's affordance catalog.

## Capability Validation Rules

The Universe Compiler validates affordance capabilities to ensure configuration correctness at compile time.

### Prerequisite Capabilities (UAC-VAL-010)

**Rule**: `PrerequisiteCapability.required_affordances` must only reference affordances that exist in `affordances.yaml`.

**Example - Valid**:
```yaml
affordances:
  - id: "Foundation"
    name: "Foundation Course"
    effect_pipeline:
      on_completion:
        - meter: energy
          amount: 0.1

  - id: "Advanced"
    name: "Advanced Course"
    capabilities:
      - type: prerequisite
        required_affordances: ["Foundation"]  # Valid - Foundation exists
    effect_pipeline:
      on_completion:
        - meter: energy
          amount: 0.2
```

**Example - Invalid**:
```yaml
affordances:
  - id: "Advanced"
    name: "Advanced Course"
    capabilities:
      - type: prerequisite
        required_affordances: ["NonExistent"]  # ERROR: NonExistent does not exist
    effect_pipeline:
      on_completion:
        - meter: energy
          amount: 0.2
```

**Error Message**: `Prerequisite affordance 'NonExistent' does not exist in affordances.yaml`

### Skill Scaling Capabilities (UAC-VAL-012)

**Rule**: `SkillScalingCapability.skill` must reference an existing meter defined in `bars.yaml`.

**Example - Valid**:
```yaml
# bars.yaml
bars:
  - name: fitness
    range: [0.0, 1.0]
    # ... other fields

# affordances.yaml
affordances:
  - id: "Training"
    name: "Gym Training"
    capabilities:
      - type: skill_scaling
        skill: fitness  # Valid - fitness meter exists
        base_multiplier: 0.5
        max_multiplier: 2.0
    effect_pipeline:
      on_completion:
        - meter: fitness
          amount: 0.1
```

**Example - Invalid**:
```yaml
affordances:
  - id: "Training"
    name: "Gym Training"
    capabilities:
      - type: skill_scaling
        skill: nonexistent_meter  # ERROR: No such meter
        base_multiplier: 0.5
        max_multiplier: 2.0
    effect_pipeline:
      on_completion:
        - meter: fitness
          amount: 0.1
```

**Error Message**: `Skill scaling capability references non-existent meter 'nonexistent_meter'. Valid meters: ['energy', 'fitness', 'health', ...]`

**Rationale**: Skill scaling modifies effects based on a meter's value. The meter must exist for the scaling to function.

## See Also

- [The Universe Compiler](../architecture/COMPILER.md) - Full compiler pipeline documentation 
- [Learner configuration](./learner.md) - algorithm, optimizer, loss, replay and update
- [Variables Reference](./variables.md) - VFS configuration guide
