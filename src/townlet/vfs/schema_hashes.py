"""Derive VFS product identities from their typed contracts."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from townlet.identity import identity, resolve_value
from townlet.vfs.schema import VariableDef, WriteSpec

if TYPE_CHECKING:
    from townlet.identity import ResolvedValue
    from townlet.universe.dto import RuntimeAction
    from townlet.vfs.profiles import CompiledGlobalProfile, CompiledItemProfile
    from townlet.world.expression.checked import Expr

# v2 includes the entry snapshot of parallel commands (including their
# immediate hooks) and source-bound action reads. Gate resume and comparison
# even when the declarations and random draw addresses are unchanged.
# v3 reads an effect's elapsed and remaining ticks as exact integers.
# v4 makes agent_id an agent_ref, and an observed item reference counts within its own world.
EXPRESSION_SEMANTICS_VERSION = "consumer-snapshot-v4"


def compute_variable_schema_hash(variables: Iterable[VariableDef], item_profiles: Mapping[str, CompiledItemProfile]) -> str:
    """Bind the registry and qualified item state in separate namespaces."""
    for name, profile in item_profiles.items():
        if name != profile.profile_name:
            raise ValueError(f"Item profile mapping key {name!r} disagrees with profile identity {profile.profile_name!r}")
    return identity((tuple(sorted(variables, key=lambda v: v.id)), item_profiles))


def compute_expression_schema_hash(
    *,
    global_profile: CompiledGlobalProfile | None,
    agent_profile: CompiledGlobalProfile | None,
) -> str:
    """Hash the dependency graph, independent of its chosen topological order."""

    def unordered(profile: CompiledGlobalProfile | None) -> CompiledGlobalProfile | None:
        return None if profile is None else replace(profile, variables=sorted(profile.variables, key=lambda var: var.name))

    return identity((EXPRESSION_SEMANTICS_VERSION, unordered(global_profile), unordered(agent_profile)))


def compute_action_schema_hash(actions: Iterable[RuntimeAction], checked: Mapping[str, Expr]) -> str:
    """Bind execution ids, enabled masks, checked writes and custom legality in action-id order."""
    bound: list[tuple[RuntimeAction, ResolvedValue] | tuple[RuntimeAction, ResolvedValue, Expr]] = []
    for action in sorted(actions, key=lambda entry: entry.id):
        site = f"actions:{action.name}:writes"
        writes = resolve_value(
            tuple(WriteSpec.model_validate(write) for write in action.writes),
            site=site,
            operands={key: expr for key, expr in checked.items() if key.startswith(f"{site}[")},
        )
        site = f"actions:{action.name}:when"
        if action.source == "custom" and site in checked:
            bound.append((action, writes, checked[site]))
        else:
            bound.append((action, writes))
    return identity(tuple(bound))


def compute_vfs_hash(
    variable_schema_hash: str,
    observation_schema_hash: str,
    action_schema_hash: str,
    transition_graph_hash: str,
    expression_schema_hash: str,
) -> str:
    """Bind storage, observation and dynamics for the checkpoint gate."""
    return identity((variable_schema_hash, observation_schema_hash, action_schema_hash, transition_graph_hash, expression_schema_hash))
