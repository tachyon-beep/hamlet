# Drive As Code Configuration

> **Authoring transport updated 2026-10-01 (declaration-store Cut A).** Each level requires
> a typed `drive:` declaration. `drive.yaml` is the shipped filename convention; another
> `.yaml`/`.yml` name has the same meaning when its content and scope are unchanged.
> Diagnostics use its actual source origin. This front-end change does not establish that
> every reward strategy described below is implemented end to end.


---
## AI-Friendly Frontmatter

**Purpose**: Declarative reward function specification for HAMLET RL environments

**When to Read**: Working with reward structures, A/B testing reward strategies, or configuring training runs

**AI-Friendly Summary**:
Drive As Code (DAC) is a declarative reward function compiler that extracts all reward logic from Python into composable YAML configurations. It enables researchers to A/B test reward structures without code changes. DAC compiles YAML specs into GPU-native computation graphs with three components: (1) **Extrinsic** strategies (8 types for base rewards), (2) **Intrinsic** exploration drives (RND, ICM, count-based), and (3) **Shaping** bonuses (11 types for behavioral incentives). Modifiers enable context-sensitive reward adjustment (e.g., crisis suppression). Final composition: `total_reward = compose(extrinsic + (intrinsic × modifiers) + shaping)`, where `compose` is the optional tanh and clip of the `composition` block.

**Reading Strategy**:
- **Quick Reference**: Jump to "Field Reference" section for specific field documentation
- **Examples**: See "Curriculum Examples" section for real configs from L0-L3
- **Strategy Details**: Read "Extrinsic Strategies" or "Shaping Bonuses" for implementation details
- **First-Time Users**: Read "Overview" → "File Structure" → "Curriculum Examples"

**Related Documents**:
- `docs/plans/2025-11-12-drive-as-code-implementation.md` - Implementation plan
- `docs/guides/dac-migration.md` - Migration guide from old reward_strategy
- `docs/config-schemas/training.md` - Training configuration
- `docs/config-schemas/bars.md` - Meter definitions

---

**Scope**: Required level-scope `drive:` declaration, conventionally
`<config_pack>/levels/<level>/drive.yaml`. It may share a multi-document file with other
families; duplicate drive declarations at the same level refuse.
See [declaration discovery](declarations.md).

**Status**: PRODUCTION (TASK-004C Complete)

**Pattern**: All reward parameters must be explicitly specified (no-defaults principle). This ensures reproducibility and prevents silent behavioral changes.

---

## Overview

Drive As Code (DAC) is a declarative reward function system that separates reward specification from implementation. Instead of hardcoding reward logic in Python, operators define reward structures in YAML configuration files. The DACEngine compiles these specs into optimized GPU-native computation graphs.

### Key Benefits

1. **A/B Testing**: Change reward structures without touching code
2. **Reproducibility**: Checkpoints include drive_hash for provenance
3. **Composability**: Mix extrinsic strategies, intrinsic drives, and shaping bonuses
4. **Pedagogical Value**: Expose "interesting failures" (like reward hacking) as teaching moments
5. **GPU Optimization**: All operations vectorized across agents

### Architecture

```
YAML Config → Pydantic DTOs → Compiler Validation → Runtime Execution
     ↓              ↓                    ↓                    ↓
drive_as_code → DriveAsCodeConfig → DACEngine → GPU Tensors
```

**Components**:
- **Modifiers**: Range-based multipliers for context-sensitive adjustment
- **Extrinsic**: Base reward strategies (8 types)
- **Intrinsic**: Exploration drives (RND, ICM, count-based, adaptive, none)
- **Shaping**: Behavioral incentives (11 types)
- **Composition**: Normalization (tanh), then clipping

**Formula**:
```python
total = extrinsic + intrinsic × runtime_intrinsic_scale × effective_intrinsic_weight + shaping
total_reward = clip(tanh(total) if normalize else total)   # each step only when declared
composition = total_reward − total  # published fourth component

where:
    effective_intrinsic_weight = base_weight × modifier₁ × modifier₂ × ...
```

---

## File Structure

```yaml
drive:
  modifiers:
    <modifier_name>:
      bar: <bar_id>              # OR variable: <vfs_variable>
      ranges:
        - name: <range_name>
          min: <float>
          max: <float>
          multiplier: <float>

  extrinsic:
    type: <strategy_type>        # multiplicative | constant_base_with_shaped_bonus | ...
    # ... strategy-specific fields ...
    apply_modifiers: [<mod1>, <mod2>]

  intrinsic:
    strategy: <strategy_name>    # rnd | icm | count_based | adaptive_rnd | none
    base_weight: <float>
    apply_modifiers: [<mod1>, <mod2>]

  shaping:
    - type: <bonus_type>         # approach_reward | completion_bonus | ...
      # ... bonus-specific fields ...

  composition:
    normalize: <bool>
    clip:                        # or `clip: null`
      min: <float>
      max: <float>
```

---

## Field Reference

### Top-Level Fields

#### `modifiers` (dict, REQUIRED)

**Type**: `dict[str, ModifierConfig]`
**Required**: Yes (can be empty dict)
**Example**:
```yaml
modifiers:
  energy_crisis:
    bar: energy
    ranges:
      - name: crisis
        min: 0.0
        max: 0.3
        multiplier: 0.0
      - name: normal
        min: 0.3
        max: 1.0
        multiplier: 1.0
```

Named modifier definitions. Modifiers apply range-based multipliers to intrinsic weight or extrinsic rewards based on bar/variable values.

**Use Cases**:
- **Crisis suppression**: Disable intrinsic curiosity when resources critically low
- **Temporal decay**: Reduce rewards over time
- **Boredom boost**: Increase exploration when performance plateaus

**Validation**:
- Keys are unique modifier names
- All referenced modifiers must be defined before use

---

#### `extrinsic` (ExtrinsicStrategyConfig, REQUIRED)

**Type**: `ExtrinsicStrategyConfig`
**Required**: Yes
**Example**:
```yaml
extrinsic:
  type: multiplicative
  base: 1.0
  bars: [energy, health]
  apply_modifiers: []
```

Base reward strategy configuration. Defines how to compute extrinsic rewards from meter values.

**See**: "Extrinsic Strategies" section for all 8 strategy types

**Validation**:
- `type` must be one of 8 supported strategies; it selects that strategy's own schema
- A field the selected strategy does not read is refused (for example `base_reward` on `additive_unweighted`, which reads `base`)
- Every field of the selected strategy is required, including `apply_modifiers` (write `[]` for none)
- Referenced bars must exist in bars.yaml
- Referenced variables must exist in the canonical variables declaration

---

#### `intrinsic` (required)

Declare one of `none`, `rnd`, `adaptive_rnd`, `icm`, or `count_based`.
`none` accepts only `strategy: none`. Every curiosity strategy requires
`base_weight`, `apply_modifiers`, `scope` (`shared` or `per_world`) and
`initial_weight`, plus its own provider blocks below. Unselected fields are
refused.

---

#### `shaping` (list[ShapingBonusConfig], REQUIRED)

**Type**: `list[ShapingBonusConfig]`
**Required**: Yes (can be empty list)
**Example**:
```yaml
shaping:
  - type: approach_reward
    weight: 0.5
    target_affordance: Bed
    max_distance: 10.0
  - type: completion_bonus
    weight: 1.0
    affordance: Job
```

Behavioral shaping bonuses. Encourages specific agent behaviors without modifying base reward structure.

**See**: "Shaping Bonuses" section for all 11 bonus types

**Validation**:
- Each bonus must have valid `type` field
- Referenced affordances must exist in the pack's affordance vocabulary **and be deployed on the level** (`training.enabled_affordances`). A bonus on an affordance the level does not deploy could never be paid and is refused (`DAC-REF-017`).
- `timing_bonus` requires a level with active temporal mechanics (`stratum.temporal_support: enabled` and `curriculum.active_temporal: true`); without a clock it could never be paid and is refused (`DAC-REF-018`).
- A `timing_bonus` hour at or past the level's resolved day length never comes and is refused (`DAC-REF-019`); a `diversity_bonus` asking for more unique affordances than the level deploys is refused (`DAC-REF-020`); `approach_reward` on an aspatial substrate, where every distance is zero, is refused (`DAC-REF-021`).
- Every number in a drive must be finite: `.nan` and `.inf` are refused in any field.
- Referenced bars/variables must exist

---

#### `terminal_rewards`

This field must be present exactly when a level authors [terminals](terminals.md).
List each authored id once. A lowered lethal terminal cannot appear in the list.

```yaml
  terminal_rewards:
    - {terminal: goal, value: "1.0 + 0.25 * bar.fuel"}
    - {terminal: out_of_fuel, value: "-1.0"}
```

Each `value` is a numeric expression in the same read context as a terminal
predicate. Unlike dense DAC strategies, it sees raw meters. On the firing step
all ordinary reward components are zeroed, and the winning terminal's payment
is delivered and published as `extrinsic` without normalize or clip.
A lowered lethal terminal pays zero. Done lanes on later steps still pay zero.
The composition residual for the terminal step accounts only for float32
rounding. An episode time-limit truncation does not change the step reward.

#### `composition` (CompositionConfig, REQUIRED)

**Type**: `CompositionConfig`
**Required**: Yes
**Example**:
```yaml
composition:
  normalize: false
  clip: null
```

What happens to the composed total. The steps run in this order:

1. `total = extrinsic + intrinsic + shaping`
2. `normalize: true` replaces it with `tanh(total)`, a value in (-1, 1)
3. `clip: {min: a, max: b}` then clamps it to `[a, b]`

```yaml
composition:
  normalize: false
  clip:
    min: -1.0
    max: 2.0     # a total of 5.0 is delivered as 2.0
```

**Fields**:
- `normalize` (bool, required): Apply `tanh` to the total reward
- `clip` (`{min, max}` | null, required): Clamp the total reward to the closed interval; `null` leaves it unclamped. `min` must be below `max`.

The reported `extrinsic`, `intrinsic` and `shaping` components are the terms before
composition. A fourth component, `composition`, carries what the two steps changed
(delivered total minus the sum of the other three, including float32 rounding). The episode
residual is derived from the independently accumulated delivered, extrinsic, intrinsic, and
shaping columns, not from the sum of step residuals. Episode totals and replay prefixes use
`math.fsum` over the eligible steps so cancellation does not lose small rewards.
Episode sinks require the exact residual derived from their published totals, and recording
metadata must also exactly match the totals recomputed from its frames. The step ledger's
identity check allows float32 delivery roundoff at the scale of the largest term.
The residual is visible in the run database, recordings and TensorBoard (`composition_reward`).
A lane that is done on the tick keeps a total of 0, even when the clip interval excludes 0.

Authored constants used in reward arithmetic must have magnitude at most 16,777,216 (2²⁴)
to limit float32 overflow risk. Integer thresholds and times compared with runtime tensors
must fit signed int64. Other numeric fields, such as count-provider settings, retain their own
finite-value and range checks. DAC rejects non-finite components or delivered rewards before
replay or telemetry receives them.

Reward components are always logged; there is no switch for it in the drive (a logging
switch here would move `drive_hash` without changing the reward).

**Validation**:
- Both fields required (no defaults); any other key is refused

---

## Modifiers

### ModifierConfig

Range-based multipliers for contextual reward adjustment.

**Fields**:
- `bar` (string | null): Bar name to monitor (mutually exclusive with `variable`)
- `variable` (string | null): VFS variable name to monitor (mutually exclusive with `bar`)
- `ranges` (list[RangeConfig]): Range definitions with multipliers

For a meter source, DAC uses the fraction of its declared range, `(value - min) / (max - min)`. A variable source supplies its engine-readable value directly.

**Range Coverage**: Ranges must cover [0.0, 1.0] without gaps or overlaps.

**Values outside [0.0, 1.0]**: A meter fraction is always inside the ranges. A variable source may not be: a value below the lowest range takes the lowest range's multiplier, and a value above the top range takes the top range's.

### RangeConfig

Single range in a modifier.

**Fields**:
- `name` (string): Human-readable range name
- `min` (float): Range minimum (inclusive)
- `max` (float): Range maximum (exclusive for all but last)
- `multiplier` (float): Multiplier to apply when value in this range

**Example**:
```yaml
modifiers:
  energy_crisis:
    bar: energy
    ranges:
      - name: crisis
        min: 0.0
        max: 0.2
        multiplier: 0.0      # Suppress intrinsic in crisis
      - name: low
        min: 0.2
        max: 0.4
        multiplier: 0.3      # Partial suppression
      - name: normal
        min: 0.4
        max: 1.0
        multiplier: 1.0      # Full intrinsic weight
```

**Pedagogical Note**: Crisis suppression prevents "Low Energy Delirium" bug where agents exploit low extrinsic rewards to maximize intrinsic exploration.

---

## Extrinsic Strategies

DAC supports 8 extrinsic reward strategies. Each strategy defines how to compute base rewards from meter values.

`type` selects the strategy's schema. Every field listed for a strategy is required, and a field listed for a different strategy is refused. Every strategy takes `apply_modifiers` (list of modifier names, `[]` for none): the reward is multiplied by each listed modifier. A meter enters every formula as the fraction of its declared range.

### 1. multiplicative

**Formula**: `reward = base × bar₁ × bar₂ × ...`

**Use Case**: Compound survival incentive (all bars must be high)

**Fields**:
- `base` (float): Multiplicative base. Zero is valid.
- `bars` (list[str]): Bar names to multiply; an empty list leaves `base`
- `apply_modifiers` (list[str]): Modifiers to apply

**Example**:
```yaml
extrinsic:
  type: multiplicative
  base: 1.0
  bars: [energy, health]
  apply_modifiers: []
```

**Pedagogical Note**: With a high intrinsic weight and no crisis suppression, this sets up the "Low Energy Delirium" condition: as the bars fall, novelty can dominate the reward. Whether trained agents exploit it is unmeasured.

---

### 2. constant_base_with_shaped_bonus

**Formula**: `reward = base_reward + Σ(bar_bonuses) + Σ(variable_bonuses)`

**Bar Bonus Formula**: `bonus = scale × (bar_value - center)`

**Use Case**: Fixes "Low Energy Delirium" - constant base prevents reward hacking

**Fields**:
- `base_reward` (float): Constant survival reward. Zero is valid.
- `bar_bonuses` (list[BarBonusConfig]): Bar-based bonuses
- `variable_bonuses` (list[VariableBonusConfig]): VFS variable bonuses
- `apply_modifiers` (list[str]): Modifiers to apply

**BarBonusConfig**:
- `bar` (string): Bar name
- `center` (float in [0, 1]): Neutral point (no bonus/penalty)
- `scale` (float > 0): Bonus magnitude

**VariableBonusConfig**:
- `variable` (string): VFS variable name
- `weight` (float): Weight (can be negative)

**Example**:
```yaml
extrinsic:
  type: constant_base_with_shaped_bonus
  base_reward: 1.0
  bar_bonuses:
    - bar: energy
      center: 0.5
      scale: 0.5
    - bar: health
      center: 0.5
      scale: 0.5
  variable_bonuses: []
  apply_modifiers: []
```

**Pedagogical Note**: This is the "fixed" strategy compared to multiplicative - demonstrates importance of reward structure design.

---

### 3. additive_unweighted

**Formula**: `reward = base + Σ(bars)`

**Use Case**: Encourage high total across all resources

**Fields**:
- `base` (float): Additive base
- `bars` (list[str]): Bar names to sum
- `apply_modifiers` (list[str]): Modifiers to apply

**Example**:
```yaml
extrinsic:
  type: additive_unweighted
  base: 0.0
  bars: [energy, health, satiation]
  apply_modifiers: []
```

---

### 4. weighted_sum

**Formula**: `reward = base + Σ(scale_i × bar_i)`

**Use Case**: Different importance for different resources

**Fields**:
- `base` (float): Base value
- `bar_bonuses` (list): Each entry is `bar` (string) and `scale` (float, the weight; negative for a penalty). There is no `center` here.
- `apply_modifiers` (list[str]): Modifiers to apply

**Example**:
```yaml
extrinsic:
  type: weighted_sum
  base: 0.0
  bar_bonuses:
    - bar: health
      scale: 2.0     # Weight for health
    - bar: energy
      scale: -1.0    # Penalty proportional to energy
  apply_modifiers: []
```

---

### 5. polynomial

**Formula**: `reward = base + Σ(scale_i × bar_i^center_i)`

**Use Case**: Non-linear reward scaling

**Fields**:
- `base` (float): Base value
- `bar_bonuses` (list): Each entry is `bar` (string), `center` (float ≥ 0, the exponent) and `scale` (float, the weight; negative for a penalty)
- `apply_modifiers` (list[str]): Modifiers to apply

**Example**:
```yaml
extrinsic:
  type: polynomial
  base: 0.0
  bar_bonuses:
    - bar: energy
      center: 2.0    # Exponent (quadratic)
      scale: 1.0     # Weight
  apply_modifiers: []
```

---

### 6. threshold_based

**Formula**: `reward = base + Σ(scale_i if bar_i ≥ center_i else 0)`

**Use Case**: Binary milestones (bonus while a bar is at or above a threshold)

**Fields**:
- `base` (float): Base value
- `bar_bonuses` (list): Each entry is `bar` (string), `center` (float in [0, 1], the threshold) and `scale` (float, the amount added; negative for a penalty)
- `apply_modifiers` (list[str]): Modifiers to apply

**Example**:
```yaml
extrinsic:
  type: threshold_based
  base: 0.0
  bar_bonuses:
    - bar: energy
      center: 0.8    # Threshold
      scale: 5.0     # Bonus when energy ≥ 0.8
  apply_modifiers: []
```

---

### 7. aggregation

**Formula**: `reward = base + min(bars)`

**Use Case**: Reward worst bar (bottleneck incentive)

**Fields**:
- `base` (float): Base value
- `bars` (list[str], at least one): Bars to aggregate
- `apply_modifiers` (list[str]): Modifiers to apply

The aggregation is always `min`; there is no operation field.

**Example**:
```yaml
extrinsic:
  type: aggregation
  base: 0.0
  bars: [energy, health, satiation]
  apply_modifiers: []
```

---

### 8. vfs_variable

**Formula**: `reward = variable_value`

**Use Case**: Delegate reward computation to VFS (escape hatch for custom logic)

**Fields**:
- `variable` (string): The variable that holds the reward
- `apply_modifiers` (list[str]): Modifiers to apply

**Example**:
```yaml
extrinsic:
  type: vfs_variable
  variable: custom_reward_function
  apply_modifiers: []
```

The variable must be a declared global or agent variable of type scalar or bool (see
[variables](variables.md)); an undeclared name is refused at compile (`DAC-REF-016`). Shipped witness: `configs/test/drive_vfs_variable`.
Reward evaluation reads as engine, so a hidden engine-readable variable can be the reward
without being exposed to the agent. To add a weighted variable to a constant or to meter
terms instead, use `variable_bonuses` on `constant_base_with_shaped_bonus`.

There is no `hybrid` strategy. A base plus centred, weighted meters is
`constant_base_with_shaped_bonus`.

---

## Intrinsic Strategies

DAC supports 5 intrinsic exploration strategies.

### 1. rnd (Random Network Distillation)

**Method**: Novelty = prediction error between fixed random network and trained predictor

**Normalization**: novelty is divided by the running root mean square of every novelty value the provider has scored during training (`sqrt(var + mean²)`), so a steady novelty level stays a steady reward of magnitude about 1. A provider that has scored nothing yet returns novelty unscaled.

**Use Case**: State-space exploration, novelty-seeking

**Fields**:
- `strategy: rnd`
- `base_weight` (float): Base intrinsic weight in [0.0, 1.0]
- `apply_modifiers` (list[str]): Modifiers for contextual adjustment
- `rnd_config` (required): RND predictor parameters (see "Provider parameter blocks")

**Example**:
```yaml
intrinsic:
  strategy: rnd
  base_weight: 0.1
  apply_modifiers: [energy_crisis]
  scope: per_world
  initial_weight: 0.1
  rnd_config:
    feature_dim: 128
    learning_rate: 0.001
    predictor_batch_size: 32
```

The shipped default curriculum uses adaptive RND.

---

### 2. icm (Intrinsic Curiosity Module)

**Method**: Novelty = forward model prediction error

**Use Case**: Action-conditioned exploration

**Fields**:
- `strategy: icm`
- `base_weight` (float): Base intrinsic weight
- `apply_modifiers` (list[str]): Modifiers
- `icm_config` (required): ICM parameters (see "Provider parameter blocks")

---

### 3. count_based

**Method**: Novelty = 1/√count(state)

**Use Case**: Tabular exploration, discrete state spaces

**Fields**:
- `strategy: count_based`
- `base_weight` (float): Base intrinsic weight
- `apply_modifiers` (list[str]): Modifiers
- `count_config` (required): Count-based parameters (see "Provider parameter blocks")

---

### 4. adaptive_rnd

**Method**: RND with performance-based weight decay

**Use Case**: Anneal exploration as agent improves

**Fields**:
- `strategy: adaptive_rnd`
- `base_weight` (float): Initial intrinsic weight
- `apply_modifiers` (list[str]): Modifiers
- `adaptive_config` (required alongside `rnd_config`): Annealing parameters (see "Provider parameter blocks")

**Annealing Logic**: Annealing uses the variance threshold and a survival gate declared in `adaptive_config`.

**Example**:
```yaml
intrinsic:
  strategy: adaptive_rnd
  base_weight: 0.5
  apply_modifiers: []
  scope: per_world
  initial_weight: 0.1
  rnd_config: {feature_dim: 128, learning_rate: 0.0001, predictor_batch_size: 32}
  adaptive_config:
    threshold: 100.0
    decay_rate: 0.995
    min_weight: 0.01
    min_survival_fraction: 0.4
    survival_window: 100
```

---

### 5. none

**Method**: No intrinsic rewards (pure extrinsic)

**Use Case**: Ablation studies, curriculum levels without exploration

**Fields**:
- `strategy: none`

**Example**:
```yaml
intrinsic:
  strategy: none
```

---

### Provider parameter blocks

The selected blocks are the only home for these values. All listed fields are
required whenever their block applies.

| Strategy | Block | Fields |
|---|---|---|
| `rnd`, `adaptive_rnd` | `rnd_config` | `feature_dim`, `learning_rate`, `predictor_batch_size` |
| `adaptive_rnd` | `adaptive_config` | `threshold`, `decay_rate`, `min_weight`, `min_survival_fraction`, `survival_window` |
| `count_based` | `count_config` | `quantization_width`, `max_entries` |
| `icm` | `icm_config` | `feature_dim`, `hidden_dim`, `learning_rate`, `inverse_weight`, `forward_weight`, `predictor_batch_size` |

Neural curiosity paces one predictor update per service tick and services its
FIFO before admitting to a full queue. The queue holds the larger of a
predictor batch or twice the number of worlds the predictor owns.

---

## Shaping Bonuses

DAC supports 11 shaping bonus types for behavioral incentives.

### 1. approach_reward

**Purpose**: Reward moving closer to target affordance

**Use Case**: Guide agents toward needed resources

**Fields**:
- `type: approach_reward`
- `weight` (float): Bonus magnitude
- `target_affordance` (string): Affordance to approach
- `max_distance` (float): Distance beyond which bonus = 0

**Formula**: `bonus = weight × (1 - distance / max_distance)`

**Example**:
```yaml
shaping:
  - type: approach_reward
    weight: 0.5
    target_affordance: Bed
    max_distance: 10.0
```

---

### 2. completion_bonus

**Purpose**: Fixed bonus when agent completes affordance interaction

**Use Case**: Encourage completing activities

**Fields**:
- `type: completion_bonus`
- `weight` (float): Bonus magnitude
- `affordance` (string): Affordance to reward

**Example**:
```yaml
shaping:
  - type: completion_bonus
    weight: 1.0
    affordance: Job
```

---

### 3. efficiency_bonus

**Purpose**: Bonus for maintaining bar above threshold

**Use Case**: Encourage resource efficiency

**Fields**:
- `type: efficiency_bonus`
- `weight` (float): Bonus magnitude
- `bar` (string): Bar to monitor
- `threshold` (float): Minimum value for bonus

**Example**:
```yaml
shaping:
  - type: efficiency_bonus
    weight: 0.5
    bar: energy
    threshold: 0.7
```

---

### 4. state_achievement

**Purpose**: Bonus when ALL bar conditions met simultaneously

**Use Case**: Reward achieving target state

**Fields**:
- `type: state_achievement`
- `weight` (float): Bonus magnitude
- `conditions` (list[BarCondition]): All must be satisfied

**BarCondition**:
- `bar` (string): Bar name
- `min_value` (float): Minimum required value

**Example**:
```yaml
shaping:
  - type: state_achievement
    weight: 2.0
    conditions:
      - bar: energy
        min_value: 0.8
      - bar: health
        min_value: 0.8
```

---

### 5. streak_bonus

**Purpose**: Bonus for consecutive uses of same affordance

**Use Case**: Reward building habits/routines

**Fields**:
- `type: streak_bonus`
- `weight` (float): Bonus magnitude
- `affordance` (string): Target affordance
- `min_streak` (int): Minimum streak length for bonus

The streak counts consecutive ticks on which the agent's interaction with the affordance succeeded. A tick with any other outcome (another action, another affordance, a failed interaction) resets it to zero, and the bonus is paid only on ticks where the streak is at least `min_streak`.

**Example**:
```yaml
shaping:
  - type: streak_bonus
    weight: 5.0
    affordance: Bed
    min_streak: 3
```

---

### 6. diversity_bonus

**Purpose**: Bonus for using many different affordances

**Use Case**: Encourage exploration of all activities

**Fields**:
- `type: diversity_bonus`
- `weight` (float): Bonus magnitude
- `min_unique_affordances` (int ≥ 1): Minimum unique affordances for bonus; at most the number the level deploys

**Example**:
```yaml
shaping:
  - type: diversity_bonus
    weight: 3.0
    min_unique_affordances: 4
```

---

### 7. timing_bonus

**Purpose**: Bonus for using affordance during specific time windows

**Use Case**: Contextually appropriate timing (e.g., sleeping at night)

**Fields**:
- `type: timing_bonus`
- `weight` (float): Base bonus weight
- `time_ranges` (list[TimeRange]): Time windows with multipliers

**TimeRange**:
- `start_hour` (int ≥ 0): Start hour, inside the level's day (`0 .. day_length - 1`)
- `end_hour` (int ≥ 0): End hour, inside the level's day; a window whose start is after its end wraps past midnight
- `affordance` (string): Affordance to reward
- `multiplier` (float): Bonus multiplier for this window

Requires a level with active temporal mechanics; on a level without a clock the bonus is
refused at compile (`DAC-REF-018`).

**Example**:
```yaml
shaping:
  - type: timing_bonus
    weight: 1.0
    time_ranges:
      - start_hour: 22
        end_hour: 6
        affordance: Bed
        multiplier: 2.0
```

---

### 8. economic_efficiency

**Purpose**: Bonus for maintaining money above threshold

**Use Case**: Financial responsibility

**Fields**:
- `type: economic_efficiency`
- `weight` (float): Bonus magnitude
- `money_bar` (string): Money bar name
- `min_balance` (float): Minimum balance for bonus

**Example**:
```yaml
shaping:
  - type: economic_efficiency
    weight: 2.0
    money_bar: money
    min_balance: 0.6
```

---

### 9. balance_bonus

**Purpose**: Bonus when all specified bars are in balanced range

**Use Case**: Encourage holistic resource management

**Fields**:
- `type: balance_bonus`
- `weight` (float): Bonus magnitude
- `bars` (list[string]): Bars to balance
- `min_value` (float): Minimum for each bar
- `max_value` (float): Maximum for each bar

**Example**:
```yaml
shaping:
  - type: balance_bonus
    weight: 3.0
    bars: [energy, health, satiation]
    min_value: 0.6
    max_value: 1.0
```

---

### 10. crisis_avoidance

**Purpose**: Penalty when any bar drops below crisis threshold

**Use Case**: Discourage near-death states

**Fields**:
- `type: crisis_avoidance`
- `weight` (float): Penalty magnitude (applied as negative)
- `bars` (list[string]): Bars to monitor
- `crisis_threshold` (float): Threshold below which penalty applies

**Example**:
```yaml
shaping:
  - type: crisis_avoidance
    weight: 5.0
    bars: [energy, health]
    crisis_threshold: 0.2
```

---

### 11. vfs_variable

**Purpose**: Custom shaping logic via VFS variable

**Use Case**: Escape hatch for arbitrary shaping signals

**Fields**:
- `type: vfs_variable`
- `variable` (string): VFS variable name
- `weight` (float): Weight to apply

**Example**:
```yaml
shaping:
  - type: vfs_variable
    variable: custom_shaping_signal
    weight: 1.0
```

---

## Curriculum Examples

### L0_0_minimal (Temporal Credit Assignment)

Only energy changes. Health stays at 1.0, so the multiplicative extrinsic term
reduces to energy. The relatively high intrinsic weight has no crisis suppression.

```yaml
drive:
  # Bug side of "Low Energy Delirium". Differs from L0_5 only in the three
  # lesson knobs: extrinsic type, no energy_crisis suppression, base_weight.
  modifiers: {}
  extrinsic:
    type: multiplicative
    base: 1.0
    bars: [energy, health]      # health is pinned at 1.0 in this level
    apply_modifiers: []
  intrinsic:
    strategy: adaptive_rnd
    base_weight: 0.5
    apply_modifiers: []
    scope: per_world
    initial_weight: 1.0
    rnd_config:
      feature_dim: 128
      learning_rate: 0.0001
      predictor_batch_size: 256
    adaptive_config:
      threshold: 100.0
      decay_rate: 0.995
      min_weight: 0.01
      min_survival_fraction: 0.4
      survival_window: 100
  shaping: []
  composition:
    normalize: false
    clip: null
```

---

### L0_5_dual_resource (Multiple Resources)

The extrinsic reward has a constant base and bonuses for energy and health.
The `energy_crisis` modifier zeros weighted intrinsic reward below 0.2 energy.

```yaml
drive:
  # Fix side of "Low Energy Delirium". Differs from L0_0 only in the three
  # lesson knobs: extrinsic type, energy_crisis suppression, base_weight.
  modifiers:
    energy_crisis:
      bar: energy
      ranges:
      - name: range_0
        min: 0.0
        max: 0.2
        multiplier: 0.0
      - name: range_1
        min: 0.2
        max: 1.0
        multiplier: 1.0
  extrinsic:
    type: constant_base_with_shaped_bonus
    base_reward: 0.01
    bar_bonuses:
    - bar: energy
      center: 0.0
      scale: 0.5
    - bar: health
      center: 0.0
      scale: 0.5
    variable_bonuses: []
    apply_modifiers: []
  intrinsic:
    strategy: adaptive_rnd
    base_weight: 0.1
    apply_modifiers:
    - energy_crisis
    scope: per_world
    initial_weight: 1.0
    rnd_config:
      feature_dim: 128
      learning_rate: 0.0001
      predictor_batch_size: 256
    adaptive_config:
      threshold: 100.0
      decay_rate: 0.995
      min_weight: 0.01
      min_survival_fraction: 0.4
      survival_window: 100
  shaping: []
  composition:
    normalize: false
    clip: null
```

The clean A/B uses L0_0's world with L0_5's `drive.yaml` as the treatment, a one-file
swap. The reward contrast is authored, but its effect on learned behaviour is unmeasured.

---

### L1, L2 and L3 (shared drive)

`L1_full_observability`, `L2_partial_observability` and `L3_temporal_mechanics` ship one identical
`drive.yaml`: a constant base with energy and health bonuses, `energy_crisis` suppression of the
intrinsic term, and two shaping bonuses. The levels differ in world and curriculum, not in reward.

```yaml
drive:
  modifiers:
    energy_crisis:
      bar: energy
      ranges:
      - name: range_0
        min: 0.0
        max: 0.2
        multiplier: 0.0
      - name: range_1
        min: 0.2
        max: 1.0
        multiplier: 1.0
  extrinsic:
    type: constant_base_with_shaped_bonus
    base_reward: 0.01
    bar_bonuses:
    - bar: energy
      center: 0.0
      scale: 0.5
    - bar: health
      center: 0.0
      scale: 0.5
    variable_bonuses: []
    apply_modifiers: []
  intrinsic:
    strategy: adaptive_rnd
    base_weight: 0.1
    apply_modifiers:
    - energy_crisis
    scope: per_world
    initial_weight: 1.0
    rnd_config:
      feature_dim: 128
      learning_rate: 0.0001
      predictor_batch_size: 256
    adaptive_config:
      threshold: 100.0
      decay_rate: 0.995
      min_weight: 0.01
      min_survival_fraction: 0.4
      survival_window: 100
  shaping:
  - type: approach_reward
    weight: 0.01
    target_affordance: EAT
    max_distance: 5.0
  - type: completion_bonus
    weight: 0.1
    affordance: SLEEP
  composition:
    normalize: false
    clip: null
```

---

## Advanced Patterns

### Crisis Suppression

**Pattern**: Disable intrinsic curiosity when resources critically low

```yaml
drive:
  modifiers:
    energy_crisis:
      bar: energy
      ranges:
        - name: crisis
          min: 0.0
          max: 0.2
          multiplier: 0.0  # Suppress intrinsic
        - name: normal
          min: 0.2
          max: 1.0
          multiplier: 1.0  # Full intrinsic

  extrinsic:
    type: multiplicative
    base: 1.0
    bars: [energy, health]
    apply_modifiers: []

  intrinsic:
    strategy: rnd
    base_weight: 0.5
    apply_modifiers: [energy_crisis]  # Apply suppression
    scope: per_world
    initial_weight: 0.1
    rnd_config: {feature_dim: 128, learning_rate: 0.0001, predictor_batch_size: 32}
```

---

### Multi-Modifier Chaining

**Pattern**: Chain multiple modifiers for compound effects

```yaml
drive:
  modifiers:
    energy_crisis:
      bar: energy
      ranges:
        - name: crisis
          min: 0.0
          max: 0.2
          multiplier: 0.0
        - name: normal
          min: 0.2
          max: 1.0
          multiplier: 1.0

    temporal_decay:
      variable: time_normalized
      ranges:
        - name: early
          min: 0.0
          max: 0.5
          multiplier: 1.0
        - name: late
          min: 0.5
          max: 1.0
          multiplier: 0.5  # Reduce intrinsic late in episode

  intrinsic:
    apply_modifiers: [energy_crisis, temporal_decay]  # Both applied
```

**Formula**: `effective_weight = base_weight × energy_crisis_mult × temporal_decay_mult`

---

### VFS Integration

**Pattern**: Use VFS variables for custom logic

```yaml
drive:
  extrinsic:
    type: constant_base_with_shaped_bonus
    base_reward: 1.0
    bar_bonuses: []
    variable_bonuses:
      - variable: energy_urgency  # VFS-computed urgency
        weight: 2.0
      - variable: health_urgency
        weight: 2.0
    apply_modifiers: []

  intrinsic:
    strategy: rnd
    base_weight: 0.1
    apply_modifiers: []
    scope: per_world
    initial_weight: 0.1
    rnd_config: {feature_dim: 128, learning_rate: 0.0001, predictor_batch_size: 32}

  shaping:
    - type: vfs_variable
      variable: custom_proximity_bonus
      weight: 1.0
```

**Requirement**: use canonical global/agent scalar or boolean variables. Engine access
is fixed by compiler policy; access-role fields are not part of variable authoring.

---

## Validation

### Compile-Time Validation

**Location**: `townlet.universe.compiler.UniverseCompiler`

**Checks**:
1. **Modifier references**: All bars/variables exist
2. **Extrinsic references**: All bars/variables exist
3. **Shaping references**: All affordances exist and are deployed on the level; `timing_bonus` only with a clock
4. **Modifier coverage**: Ranges cover [0.0, 1.0] without gaps
5. **Modifier self-references**: modifiers dict contains all referenced names

**Error Codes**:
- `DAC-REF-001`: Modifier references undefined bar
- `DAC-REF-002`: Modifier references undefined VFS variable
- `DAC-REF-003`: Extrinsic references undefined bar
- `DAC-REF-004`: Extrinsic bar bonus references undefined bar
- `DAC-REF-005`: Extrinsic variable bonus references undefined VFS variable
- `DAC-REF-006` … `DAC-REF-009`: Shaping bonus (approach, completion, streak, timing) references undefined affordance
- `DAC-REF-010` … `DAC-REF-015`: Shaping bonus references undefined bar or VFS variable
- `DAC-REF-016`: Extrinsic `vfs_variable` references undefined VFS variable (the refusal names the spelling to use: a registry variable's bare id)
- `DAC-REF-017`: Shaping bonus names an affordance the level does not deploy
- `DAC-REF-018`: `timing_bonus` on a level without active temporal mechanics
- `DAC-REF-019`: `timing_bonus` hour at or past the level's day length
- `DAC-REF-020`: `diversity_bonus` needs more unique affordances than the level deploys
- `DAC-REF-021`: `approach_reward` on an aspatial substrate

### Runtime Validation

**Location**: `townlet.environment.dac_engine.DACEngine`

**Checks**:
1. **VFS access control**: Internal descriptors grant engine reads; authorable access
   roles remain separate PDR-0120 work.
2. **Bar index mapping**: Bar names map to valid meter indices
3. **Tensor shapes**: All operations broadcast correctly across agents

---

## Best Practices

### 1. Start Simple

Begin with basic strategies (multiplicative, constant_base) before adding modifiers and shaping.

**Good First Config**:
```yaml
extrinsic:
  type: multiplicative
  base: 1.0
  bars: [energy]
  apply_modifiers: []

intrinsic:
  strategy: rnd
  base_weight: 0.1
  apply_modifiers: []
  scope: per_world
  initial_weight: 0.1
  rnd_config: {feature_dim: 128, learning_rate: 0.0001, predictor_batch_size: 32}

shaping: []
```

---

### 2. Use Modifiers for Crisis Suppression

Always suppress intrinsic curiosity during resource crises to prevent "Low Energy Delirium".

**Anti-Pattern**: High intrinsic weight + multiplicative reward without crisis suppression

**Correct Pattern**: Apply crisis modifier to intrinsic strategy

---

### 3. Document Pedagogical Intent

Add comments explaining what behavior the config is intended to teach/demonstrate.

```yaml
# Pedagogical Goal: Demonstrate "Low Energy Delirium" bug
# Teaching Moment: Compare against L0_5 to show importance of reward structure
drive:
  # ... config ...
```

---

### 4. A/B Test Strategy Changes

Use drive_hash for provenance when comparing different reward structures.

```bash
# Train with multiplicative
uv run scripts/run_demo.py --config configs/L1_full_observability

# Change to constant_base in the drive declaration
# Drive hash will change, enabling comparison in TensorBoard
```

---

### 5. Read the Component Breakdown

The extrinsic/intrinsic/shaping breakdown is always logged to TensorBoard
(`Rewards/Extrinsic_Mean`, `Rewards/Intrinsic_Mean`, `Rewards/Shaping_Mean`,
`Rewards/Composition_Mean`, `Rewards/Intrinsic_Weight_Mean`). `Composition` is what
`composition.normalize` and `composition.clip` changed, so the four always sum to the
delivered reward.

---

### 6. Explicit Over Implicit

Always specify all fields explicitly - no relying on defaults.

**Anti-Pattern**:
```yaml
extrinsic:
  type: multiplicative
  # Missing base and bars!
```

**Correct**:
```yaml
extrinsic:
  type: multiplicative
  base: 1.0
  bars: [energy, health]
  apply_modifiers: []  # Explicit empty list
```

---

## Troubleshooting

### CompilationError: "undefined bar"

**Cause**: DAC references bar not defined in bars.yaml

**Fix**: Add bar to bars.yaml or fix typo in the drive declaration

```yaml
# bars.yaml
bars:
  - id: energy  # Must match reference in DAC
    # ...
```

---

### CompilationError: "undefined VFS variable"

**Cause**: DAC references an unknown canonical variable identifier.

**Fix**: Declare the variable in `variables.declarations` with explicit type, scope,
initialization, lifetime and exposure; use that exact identifier in the reward rule.
Access roles are compiler-owned, not an authoring fix. See [variables](variables.md).

---

### RuntimeError: "Bar index not found"

**Cause**: Bar name doesn't map to meter index

**Fix**: Ensure bar exists in universe metadata and matches bars.yaml

---

### Unexpected Behavior: "Low Energy Delirium"

**Cause**: Multiplicative reward + high intrinsic weight without crisis suppression

**Fix**: Add crisis modifier or switch to constant_base_with_shaped_bonus

```yaml
# Option 1: Add crisis suppression
modifiers:
  energy_crisis:
    bar: energy
    ranges:
      - {name: crisis, min: 0.0, max: 0.2, multiplier: 0.0}
      - {name: normal, min: 0.2, max: 1.0, multiplier: 1.0}

intrinsic:
  apply_modifiers: [energy_crisis]

# Option 2: Switch to constant_base
extrinsic:
  type: constant_base_with_shaped_bonus
  base_reward: 1.0
  # ...
```

---

## Related Documentation

- **Implementation Plan**: `docs/plans/2025-11-12-drive-as-code-implementation.md`
- **Migration Guide**: `docs/guides/dac-migration.md`
- **Training Config**: `docs/config-schemas/training.md`
- **Bar Config**: `docs/config-schemas/bars.md`
- **VFS Config**: `docs/config-schemas/variables.md`
- **Compiler**: `docs/architecture/COMPILER.md` (design history: `docs/architecture/archive/COMPILER_ARCHITECTURE.md`)

---

## Implementation Notes

**Files**:
- DTOs: `src/townlet/config/drive_as_code.py`
- Engine: `src/townlet/environment/dac_engine.py`
- Compiler: `src/townlet/universe/compiler.py` (DAC validation)
- Compiled: `src/townlet/universe/compiled.py` (dac_config, drive_hash fields)

**Tests**:
- Unit: `tests/test_townlet/unit/config/test_drive_as_code_dto.py`
- Engine: `tests/test_townlet/unit/environment/test_dac_engine.py`
- Integration: `tests/test_townlet/integration/test_dac_integration.py`

**CLI**:
```bash
# Compile with DAC validation
python -m townlet.universe compile configs/L0_0_minimal

# Inspect compiled universe (includes drive_hash)
python -m townlet.universe inspect configs/L0_0_minimal
```

---

**Last Updated**: 2025-11-12
**Status**: PRODUCTION (TASK-004C Complete)
**Version**: 1.0
