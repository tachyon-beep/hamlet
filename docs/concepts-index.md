# Concept index: where each old mechanic went

Townlet used to give many mechanics a name and a schema of their own: a reward strategy, a
shaping type, an action flag. Most of them are now written in the general language: expression
terms, declared variables and authored terminals. This page maps each old name to how it is
written now, and gives the test or config pack that shows it works.

- **Now written as** gives the spelling or recipe and links to its reference section.
- **Proof** paths are relative to `tests/test_townlet/` unless they start with `configs/`. A
  `[name]` suffix picks one case of a parametrized test.
- An old-shape declaration is refused where it is written. Rewrite it as shown here.
- Mechanics that were removed and not rewritten are listed under [Removed](#removed); fields that never
  did anything are under [Deleted inert surface](#deleted-inert-surface).

## Rewards (drive)

Each recipe is one term in `configs/test/drive_recipes` (level `L0_recipes`), and
`integration/test_drive_recipes.py` checks that it pays exactly when its condition holds. `n(m)`
below means `m` for a meter bounded to `[0, 1]` and `fraction(m)` otherwise.
In the Proof column, `recipes[id]` is short for
`integration/test_drive_recipes.py::test_term_pays_exactly_when_its_condition_holds[id]`.

| Old mechanic | Now written as | Proof |
| --- | --- | --- |
| Extrinsic strategy `multiplicative` | A `kind: step` term, `value: 'base * n(b1) * n(b2)'` ([drive §6.1](config-schemas/drive.md#61-extrinsic-formulas)) | `recipes[multiplicative]` |
| `constant_base_with_shaped_bonus` | `value: 'base + s1 * (n(b1) - c1) + w1 * v1'` (§6.1) | `recipes[constant_base]` |
| `additive_unweighted` | `value: 'base + n(b1) + n(b2)'` (§6.1) | `recipes[additive_unweighted]` |
| `weighted_sum` | `value: 'base + s1 * n(b1) + s2 * n(b2)'` (§6.1) | `recipes[weighted_sum]` |
| `polynomial` | `value: 'base + s1 * max(n(b1), 0.0) ** c1'` (§6.1) | `recipes[polynomial]` |
| `threshold_based` | `value: 'base + where(n(b1) >= c1, s1, 0.0)'` (§6.1) | `recipes[threshold_based]` |
| `aggregation` | `value: 'base + min_all(n(b1), n(b2))'` (§6.1) | `recipes[aggregation]` |
| `vfs_variable` (extrinsic) | `value: 'v'`, or `'where(v, 1.0, 0.0)'` for a bool variable (§6.1) | `recipes[vfs_variable]`, `recipes[vfs_variable_bool]` |
| `hybrid` (a base plus scaled, optionally centred meter bonuses) | The constant-base recipe; several terms in one list add up | `recipes[constant_base]`, `integration/test_drive_recipes.py::test_ledgers_are_the_sum_of_their_terms` |
| `modifiers` and `apply_modifiers` on an extrinsic strategy | A nested `where(...)`, highest range first, multiplied into the term ([§6.2](config-schemas/drive.md#62-modifiers)) | `recipes[modified]` |
| `apply_modifiers` on curiosity, such as crisis suppression | The `learner.intrinsic.weight` expression `'where(energy >= 0.2, 1.0, 0.0)'` ([§4](config-schemas/drive.md#4-intrinsic), §6.2) | `integration/test_drive_recipes.py::test_intrinsic_weight_is_the_modifier_recipe` |
| `terminal_rewards` | `kind: terminal` terms that name the terminal. Several may pay one terminal ([§6.3](config-schemas/drive.md#63-terminal-rewards)) | `recipes[rich_reward]`, `integration/test_terminal_goal.py::test_several_terms_may_pay_one_terminal` |
| Shaping type `approach_reward` | `value: 'clamp(w * (1.0 - distance_to_affordance("A") / D), 0.0, w)'` ([§6.4](config-schemas/drive.md#64-shaping)) | `recipes[approach_eat]` |
| `completion_bonus` | `when: 'completed("A")'`, `value: 'w'` (§6.4) | `recipes[completed_sleep]` |
| `efficiency_bonus` | `when: 'n(b) >= t'` (§6.4) | `recipes[efficiency]` |
| `state_achievement` | `when: 'n(b1) >= m1 and n(b2) >= m2'` (§6.4) | `recipes[state_achievement]` |
| `vfs_variable` (shaping) | `value: 'w * v'` (§6.4) | `recipes[vfs_variable_shaping]` |
| `economic_efficiency` | `when: 'n(money) >= min_balance'` (§6.4) | `recipes[economic_efficiency]` |
| `balance_bonus` | `when: 'max_all(...) - min_all(...) <= m'` (§6.4) | `recipes[balance]` |
| `crisis_avoidance` | `when: 'n(b) > t'` (§6.4) | `recipes[crisis_avoidance]` |
| `streak_bonus`, and the engine's affordance-streak tracking | An agent variable, `where(interacted("A"), lag(streak, 1) + 1, 0)`, read by a term ([§6.5](config-schemas/drive.md#65-streak-diversity-and-timing)) | `recipes[sleep_streak_bonus]`, `integration/test_drive_recipes.py::test_streak_extends_on_same_affordance_and_breaks_on_any_other_tick` |
| `diversity_bonus`, and the engine's unique-affordance count | One `max(lag(used_a, 1), ...)` flag variable per affordance (§6.5) | `recipes[diversity]`, `integration/test_drive_recipes.py::test_interaction_recipes_count_progress_ticks` |
| `timing_bonus` | An hour clock variable and its `lag`, read with `interacted("A")` (§6.5) | `recipes[timing_work]` |
| `DACEngine`, which built reward functions from the strategy menu | Each level's drive compiles to a `reward_program` in the artifact. It is re-lowered and checked on load, and the runtime evaluates it once per step ([§8](config-schemas/drive.md#8-identity)) | `integration/test_reward_program.py::test_reward_program_is_relowered_on_load` |
| The `completed_interactions` dict | `completed("A")` and `interacted("A")` read this step's interactions in each world ([§3](config-schemas/drive.md#3-what-a-term-may-read)) | `unit/environment/test_interaction_expression_functions.py::test_interacted_is_every_progress_tick_and_completed_only_the_final_tick` |
| A metric argument to `in_range` and `direction_to_affordance` | The substrate's declared metric and boundary, toroidal on `wrap` (§3). `distance_to_affordance` still takes an optional [metric](config-schemas/expressions.md) for one reading, as in `distance_to_affordance("SLEEP", "manhattan")` | `unit/world/expression/test_substrate_geometry_functions.py::test_a_metric_argument_is_refused_at_its_origin`, `::test_metric_selection_keeps_undeployed_fallback_and_validates_literal` |
| Potential-based shaping (had no spelling) | A `kind: potential` shaping term with Φ as its `value`. It pays γ·Φ(s′) − Φ(s), and −Φ(s) on any terminal; γ is `learner.algorithm.gamma` ([§6.6](config-schemas/drive.md#66-potential-based-shaping)) | `integration/test_drive_recipes.py::test_potential_recipe_pays_gamma_phi_successor_minus_phi_entry` (level `L1_potential`), `integration/test_reward_program.py::test_potential_pays_minus_phi_entry_when_a_terminal_fires` |

A strategy-shaped drive is refused at its origin:
`integration/test_drive_refusals.py::test_old_shape_drive_is_refused_at_its_origin`.

## State and observation (variables and tokens)

| Old mechanic | Now written as | Proof |
| --- | --- | --- |
| A fixed observation vector with an activity mask and inactive slots | Typed tokens. Each row leads with a presence feature, and absence is presence 0 ([STRATA §7.2](architecture/STRATA.md#72-width-and-visibility), [token design](design/2026-08-22-token-observation-representation-design.md)) | `unit/universe/test_token_spec.py::TestTokenSpecArtifact::test_row_layout_presence_leads_each_row` |
| `observation_encoding` and grid `observation_mode` | One position contract: coordinates normalized to `[0, 1]`, egocentric deltas in `[-1, 1]` ([STRATA §7.1](architecture/STRATA.md#71-canonical-bounded-position-encoding)) | `regressions/test_observation_encoding_removed.py::test_observation_encoding_is_rejected_by_stratum_dtos`, `unit/substrate/test_config.py::test_kind_of_space_refuses_geometry_and_removed_keys` |
| A partial-observability local-window block | `active_vision: partial` clears presence and payload of spatial tokens out of range. The width does not change ([STRATA §7.3](architecture/STRATA.md#73-partial-observability)) | `unit/environment/test_token_publishers.py::TestAffordanceTokenPublisher::test_visibility_zeroes_presence_and_payload` |
| Variable scopes `pair`, `message`, `group` and `zone` | The batch is N independent single-agent worlds. `global` is per world, and nothing relates two agents yet ([variables](config-schemas/variables.md#required-variable-meaning)) | `unit/config/test_variables_dto.py::test_deleted_storage_scopes_refuse` |
| The `agent_private` scope | An `agent` variable with `readable_by: [engine]` and `exposed_to: []` ([variables](config-schemas/variables.md#resolution-access-and-artifacts)) | `unit/vfs/test_scope_surface.py::test_engine_only_agent_variable_is_private` |
| Meters declared in `environment.meters`, with `initial` and `bounds.min`/`max` in `bars` | A meter is a stored `agent` scalar in `variables` with `initial_value`, `bounds: [low, high]`, `exposed_to: [agent]` and a normalization, an ordinary variable. Its rates and cascades are `rules`, its lethal bounds `terminals`, and a `bars:` declaration refuses ([variables](config-schemas/variables.md#required-variable-meaning)) | `unit/universe/test_meters_as_variables.py::test_environment_meters_refuses_naming_the_variables_declaration`, `unit/universe/test_meters_as_variables.py::test_a_former_meter_is_an_ordinary_variable`, `unit/universe/test_declaration_validation.py::test_a_bars_declaration_refuses_naming_where_meters_went` |
| A meter's depletion rate and its threshold cascades in `bars` | `tick` rules in `rules`; a cascade is a rule whose `condition` reads the source meter and whose write drains the target ([rules](config-schemas/rules.md)) | `unit/environment/test_meters.py::TestCascadeEffects::test_step_applies_threshold_cascades_through_vtc_rules` |
| The `bar.<m>` spelling | The bare id, `m`, like any variable; `bar.m` refuses naming `m` ([variables](config-schemas/variables.md#one-spelling-per-reference)) | `unit/universe/test_meters_as_variables.py::test_a_bar_spelling_in_a_pack_refuses_at_its_line_naming_the_variable`, `unit/universe/test_meters_as_variables.py::test_the_bare_meter_id_reads_the_meter` |
| A meter's clamp to its range | `bounds` on a stored (non-expression) numeric scalar of any scope (`global`, `agent`, `affordance`, `item`); a write to a bounded variable is held to its bounds, and `fraction(x)` reads any bounded variable ([variables](config-schemas/variables.md#required-variable-meaning)) | `unit/universe/test_meters_as_variables.py::test_a_write_to_a_bounded_non_meter_variable_clamps`, `unit/universe/test_meters_as_variables.py::test_fraction_scales_any_bounded_variable_by_its_declared_bounds` |

## Actions and legality

| Old mechanic | Now written as | Proof |
| --- | --- | --- |
| `enabled_by_default` on a custom action | `level.enabled_actions` lists the selected actions in each level's `level.yaml` ([enabled actions](config-schemas/enabled_actions.md)) | `unit/universe/test_pipeline_modules.py::test_parse_pack_rejects_removed_action_fields[enabled_by_default-False]` |
| The `REST` and `MEDITATE` actions in `default_curriculum`, which had no writes | `WAIT`. `uv run python -m townlet.universe check` reports actions that always behave identically ([declarations](config-schemas/declarations.md#checking-pack-behavior)) | `unit/universe/test_compiler_check.py::test_check_fixed_flagship_has_no_indistinguishable_actions`, `::test_check_finds_duplicate_wait_and_unreachable_terminal` |
| `opening_hours` on an affordance | Put `time_in_window(day_phase, 9, 17)` in [`available_when`](config-schemas/affordances.md#opening-hours). The active level supplies the period. | `integration/test_expression_day_length.py` |
| Unfiltered `*_agents` reductions | Select every agent using `where: true` and declare an `empty:` value, for example `sum_over(energy, where: true, empty: 0.0)`. See [agent reductions](config-schemas/variables.md#agent-reductions). | `unit/world/expression/test_filtered_reductions.py` |
| `simplex_noise` | The gradient noise function is [`perlin_noise`](config-schemas/expressions.md). | `unit/vfs/test_expression_noise.py` |
| `costs` and `costs_per_tick` on an affordance | A `requires` conjunct and a leading command ([affordances](config-schemas/affordances.md#a-price)) | `unit/config/test_affordance_replaced_keys.py` |
| `modulations` in an affordances declaration | A `let` the scaled commands read ([affordances](config-schemas/affordances.md#scaling-by-a-meter-fatigue)) | `unit/config/test_affordance_replaced_keys.py` |
| A meter's `move` and `interact` depletion, charged by the engine | `after_movement` rules on `acted_movement()` and `acted("INTERACT")` ([affordances](config-schemas/affordances.md#costs-of-moving-and-of-interact)) | `unit/environment/test_action_cost_rules.py` |
| An item arena with an empty catalog, whose item actions were never legal | Refused with `ITEM_ARENA_CATALOG_EMPTY`. Set both capacities to 0 or omit `items` ([items](config-schemas/items.md#1-items-catalog-experiment-level)) | `unit/universe/test_rereview_compiler_refusals.py::test_empty_item_catalog_refuses_at_nonzero_capacity` |

## Terminals

| Old mechanic | Now written as | Proof |
| --- | --- | --- |
| A meter's lethal bound ending the episode | An authored terminal, for example `{id: energy_lethal_min, when: "energy <= 0.0"}`, listed in `stops`. The order of `stops` decides ties, and payment is the drive's terminal terms ([terminals](config-schemas/terminals.md#precedence-and-payment)) | `integration/test_terminal_goal.py::test_terminal_precedence` |
| A terminal reward | A `kind: terminal` drive term (see Rewards) | `integration/test_terminal_goal.py::test_every_authored_terminal_needs_a_terminal_term` |

## Pack layout

| Old mechanic | Now written as | Proof |
| --- | --- | --- |
| A copy of the same rules, affordances, terminals, drive, arena, learner, evaluation or item appearance in every level | One pack-scope declaration. A level that declares its own replaces it whole, with no key merge ([declarations](config-schemas/declarations.md#scope-and-discovery)) | `unit/universe/test_scoping_enforcement.py::test_pack_families_supply_only_levels_without_a_replacement`, `integration/test_terminal_goal.py::test_pack_scope_terminals_apply_until_replaced_by_level`, `integration/test_drive_refusals.py::test_pack_scope_drive_is_checked_against_every_level_that_inherits_it` |


## Removed

| Removed | Why |
| --- | --- |
| The drive's `composition` block (`normalize`, `clip`) | No pack used it, and normalizing or clipping the summed reward breaks potential-based shaping ([drive §6.7](config-schemas/drive.md#67-cap-delivery-or-the-training-target)). Clip one term with `clamp(...)`, or cap the total in `drive.delivery`. The [learner transform](config-schemas/learner.md#reward-transforms) clips or scales training targets while keeping the delivered reward in replay and reports. Proof of refusal: `unit/config/test_drive_config_dto.py::TestOldShapeRefuses::test_deleted_drive_fields_refuse` |

## Deleted inert surface

These never did anything, so nothing was lost and there is nothing to rewrite:

- The `on_early_exit` and `on_failure` interaction stages, accepted only when empty and never
  run (`unit/config/test_affordance_runtime_reachability.py::test_removed_interaction_stage_refuses_even_when_empty`).
- `environment.cascade_graph` and `environment.modulation_graph`, which repeated what the levels
  declare (`unit/config/test_environment_config_dto.py::test_environment_rejects_removed_authoring_fields`).
