"""Action-domain compiler boundary."""

from __future__ import annotations

from townlet.config.actions_config import ActionsConfig
from townlet.config.affordances_v2_config import AffordancesV2Config
from townlet.config.curriculum_config import EnabledActionsConfig
from townlet.config.items_config import ItemsCatalogConfig, build_item_command_action_name
from townlet.environment.action_labels import PRESET_LABELS, CanonicalAction, directional_preset_labels
from townlet.substrate.base import SpatialSubstrate
from townlet.substrate.grid_geometry import DiscreteGridSubstrate
from townlet.universe.dto import ActionMetadata, ActionSpaceMetadata, RuntimeAction, RuntimeActionSpace
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage
from townlet.universe.source_map import SourceMap, locate
from townlet.universe.stages import CompilationStage


class ActionCompiler:
    """Compile runtime action metadata."""

    def build_action_space_metadata(
        self,
        substrate: SpatialSubstrate,
        actions: ActionsConfig,
        enabled_actions: EnabledActionsConfig | None,
        affordances: AffordancesV2Config,
        items: ItemsCatalogConfig | None,
        action_label_overrides: dict[int, str] | None,
        *,
        source_map: SourceMap | None,
        level_name: str,
    ) -> ActionSpaceMetadata:
        """Build action space metadata using substrate actions + custom actions.

        A custom action may not take a name the substrate or the item system already binds
        (``source_map`` locates the refusal at the action's declaration); the engine's name
        wins by position in the canonical ordering, so a custom entry under it could only be
        dropped silently, writes and all.
        """
        entries: list[ActionMetadata] = []
        next_id = 0

        def _add(
            name: str,
            action_type: str,
            source: str,
            enabled: bool,
            movement_delta: tuple[float, ...] | None = None,
            description: str = "",
            source_affordance: str | None = None,
            writes: tuple[dict, ...] = (),
        ) -> None:
            nonlocal next_id
            entries.append(
                ActionMetadata(
                    id=next_id,
                    name=name,
                    type=action_type,  # type: ignore[arg-type]
                    enabled=enabled,
                    source=source,  # type: ignore[arg-type]
                    costs={},
                    description=description,
                    movement_delta=movement_delta,
                    source_affordance=source_affordance,
                    writes=writes,
                )
            )
            next_id += 1

        allow_interact = len(affordances.affordances) > 0

        allowed_names_raw = enabled_actions.custom if enabled_actions is not None else None
        custom_action_names = {custom.name for custom in actions.actions.custom_actions}
        complete_set: frozenset[str] | None = None
        if enabled_actions is not None:
            complete_set = enabled_actions.complete_set(custom_action_names)
        apply_global_filter = complete_set is not None
        allowed_names = set(allowed_names_raw) if allowed_names_raw is not None else None

        substrate_actions = substrate.get_default_actions()
        substrate_names = {a.name for a in substrate_actions}
        for action in substrate_actions:
            enabled = True
            if complete_set is not None:
                enabled = action.name in complete_set
            if action.name == "INTERACT" and not allow_interact:
                enabled = False
            movement_delta: tuple[float, ...] | None = None
            if action.type == "movement" and action.delta is not None:
                movement_delta = tuple(float(d) for d in action.delta)
            _add(
                action.name,
                action.type,
                "substrate",
                enabled,
                movement_delta=movement_delta,
                description=action.description or "",
            )

        reserved_names: set[str] = {"INTERACT"}
        if items is not None:
            reserved_names.add("GET")
            for slot_idx in range(items.max_items_per_agent):
                reserved_names.add(f"USE_SLOT_{slot_idx}")
                reserved_names.add(f"DROP_SLOT_{slot_idx}")
            for item in items.item_types:
                for item_cmd in item.interactions.local_commands:
                    reserved_names.add(build_item_command_action_name(item.id, item_cmd.name, "local"))
                for item_cmd in item.interactions.inventory_commands:
                    reserved_names.add(build_item_command_action_name(item.id, item_cmd.name, "inventory"))

        enabled_custom = set(allowed_names) if allowed_names is not None else set()
        for custom in actions.actions.custom_actions:
            if custom.name in reserved_names or custom.name in substrate_names:
                if custom.name in substrate_names:
                    owner = "the substrate's own action vocabulary"
                else:
                    owner = "the engine (INTERACT and the item actions)"
                raise CompilationError(
                    CompilationStage.LEVELS.label,
                    [
                        CompilationMessage(
                            code=ErrorCode.ACTION_NAME_RESERVED,
                            message=(
                                f"Custom action '{custom.name}' takes a name {owner} already binds; it would be dropped "
                                "silently, writes and all. Rename the custom action, or delete it if the engine's action "
                                "is the one you meant."
                            ),
                            location=locate(source_map, f"actions:{custom.name}"),
                        )
                    ],
                )
            # The label comes from what the action declares, never from its name (PDR-0045): an
            # action that writes nothing and binds no affordance is passive.
            action_type = "passive" if not custom.writes and custom.source_affordance is None else "interaction"
            if apply_global_filter and allowed_names is not None:
                enabled = custom.name in allowed_names
            else:
                enabled = custom.enabled_by_default or custom.name in enabled_custom
            _add(
                custom.name,
                action_type,
                "custom",
                enabled,
                description=custom.description or "",
                source_affordance=custom.source_affordance,
                writes=tuple(write.model_dump() for write in custom.writes),
            )

        if items is not None and items.max_items_per_agent > 0 and items.max_items_in_world > 0:
            get_enabled = True
            if apply_global_filter and allowed_names is not None:
                get_enabled = "GET" in allowed_names
            _add("GET", "interaction", "item", get_enabled)
            for slot_idx in range(items.max_items_per_agent):
                use_enabled = True
                drop_enabled = True
                if apply_global_filter and allowed_names is not None:
                    use_enabled = f"USE_SLOT_{slot_idx}" in allowed_names
                    drop_enabled = f"DROP_SLOT_{slot_idx}" in allowed_names
                _add(f"USE_SLOT_{slot_idx}", "interaction", "item", use_enabled)
                _add(f"DROP_SLOT_{slot_idx}", "interaction", "item", drop_enabled)
            for item in items.item_types:
                for item_cmd in item.interactions.local_commands:
                    name = build_item_command_action_name(item.id, item_cmd.name, "local")
                    enabled = True
                    if apply_global_filter and allowed_names is not None:
                        enabled = name in allowed_names
                    _add(name, "interaction", "item", enabled)
                for item_cmd in item.interactions.inventory_commands:
                    name = build_item_command_action_name(item.id, item_cmd.name, "inventory")
                    enabled = True
                    if apply_global_filter and allowed_names is not None:
                        enabled = name in allowed_names
                    _add(name, "interaction", "item", enabled)

        # Grid extent can make a movement unavailable without changing its action ID.
        if isinstance(substrate, DiscreteGridSubstrate) and any(mode in {"clamp", "sticky"} for mode in substrate.boundaries):
            if not any(
                action.enabled and (action.movement_delta is None or substrate.movement_is_possible(action.movement_delta))
                for action in entries
            ):
                raise CompilationError(
                    CompilationStage.LEVELS.label,
                    [
                        CompilationMessage(
                            code=ErrorCode.SUBSTRATE_ACTION_INCOMPATIBLE,
                            message="Level has no legal action on its declared grid. Enable a usable action.",
                            location=locate(source_map, f"levels/{level_name}/arena"),
                        )
                    ],
                )

        if action_label_overrides:
            unknown_ids = sorted(action_label_overrides.keys() - {entry.id for entry in entries})
            if unknown_ids:
                raise CompilationError(
                    CompilationStage.LEVELS.label,
                    [
                        CompilationMessage(
                            code=ErrorCode.ACTION_LABEL_UNKNOWN_ID,
                            message=f"Action label override refers to unknown action ID {identifier} in the compiled action space.",
                            location=locate(source_map, f"action_labels:custom[{identifier}]"),
                        )
                        for identifier in unknown_ids
                    ],
                )

        label_preset = actions.actions.labels.preset
        controls = directional_preset_labels(label_preset)
        # UP_Z ascends, decreasing the stored Z coordinate. Math names the coordinate change.
        ascend, descend = CanonicalAction.MOVE_Z_POSITIVE, CanonicalAction.MOVE_Z_NEGATIVE
        if label_preset == "math":
            ascend, descend = descend, ascend
        preset_label_map = {
            "LEFT": controls[CanonicalAction.MOVE_X_NEGATIVE],
            "RIGHT": controls[CanonicalAction.MOVE_X_POSITIVE],
            "UP": controls[CanonicalAction.MOVE_Y_POSITIVE],
            "DOWN": controls[CanonicalAction.MOVE_Y_NEGATIVE],
            "UP_Z": controls[ascend],
            "DOWN_Z": controls[descend],
        }

        complete_labels: dict[int, str] = {}
        label_description = PRESET_LABELS[label_preset].description
        label_domain = PRESET_LABELS[label_preset].domain

        for entry in entries:
            if action_label_overrides and entry.id in action_label_overrides:
                complete_labels[entry.id] = action_label_overrides[entry.id]
            elif entry.source == "substrate" and entry.type == "movement" and entry.name in preset_label_map:
                complete_labels[entry.id] = preset_label_map[entry.name]
            else:
                complete_labels[entry.id] = entry.name

        return ActionSpaceMetadata(
            total_actions=len(entries),
            actions=tuple(entries),
            labels=complete_labels,
            label_description=label_description,
            label_domain=label_domain,
        )

    def build_runtime_action_space(self, action_metadata: ActionSpaceMetadata) -> RuntimeActionSpace:
        """Build the runtime action-space artifact from compiled metadata."""
        runtime_actions = tuple(
            RuntimeAction(
                id=action.id,
                name=action.name,
                type=action.type,
                enabled=action.enabled,
                source=action.source,
                costs=dict(action.costs),
                effects={},
                delta=action.movement_delta,
                description=action.description or None,
                icon=None,
                source_affordance=action.source_affordance,
                writes=action.writes,
            )
            for action in sorted(action_metadata.actions, key=lambda entry: entry.id)
        )
        substrate_action_count = sum(1 for action in runtime_actions if action.source == "substrate")
        return RuntimeActionSpace(
            actions=runtime_actions,
            substrate_action_count=substrate_action_count,
            custom_action_count=len(runtime_actions) - substrate_action_count,
            affordance_action_count=0,
            enabled_action_names=None,
        )
