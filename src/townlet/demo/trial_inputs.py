"""Comparable held-out inputs derived from the experiment that admitted a checkpoint."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from townlet.config.world_roster import canonical_hash
from townlet.vfs.schema_hashes import EXPRESSION_SEMANTICS_VERSION
from townlet.world.expression.ast_nodes import read_paths

if TYPE_CHECKING:
    import torch

    from townlet.environment.viewer_world import ViewerWorld
    from townlet.universe.compiled import CompiledUniverse


@dataclass(frozen=True)
class InputSite:
    site: str
    variable: str
    initial_only: bool


def input_sites(compiled: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> tuple[list[InputSite], list[str]]:
    """Identify exogenous readings whose entire sequence can be compared before decisions.

    A random draw gated or parameterised by a decision need not supply the same
    event in both trials. Never certify such a stream from a matching prefix.
    """
    sites: list[InputSite] = []
    unverified: list[str] = []
    schedule = level.transition_schedule
    rules = schedule.transition_rule_program.rules
    writers = Counter(rule.variable_id for rule in rules)
    writers.update(write.variable_id for write in schedule.action_write_program.writes)
    if schedule.movement_program is not None:
        writers.update(variable for _, _, variable in schedule.movement_program.writers())
    for rule in rules:
        if rule.draw_site is None:
            continue
        if (
            rule.condition_ast is not None
            or rule.composition != "overwrite"
            or writers[rule.variable_id] != 1
            or read_paths(rule.expression_ast) - {"tick"}
        ):
            unverified.append(f"{rule.draw_site} writes {rule.variable_id} conditionally, from state, or alongside another writer")
        else:
            sites.append(InputSite(rule.draw_site, rule.variable_id, False))
    profiles = compiled.compiled_vfs_profiles
    if profiles is not None:
        for profile in (profiles.global_profile, profiles.agent_profile):
            if profile is None:
                continue
            for variable in profile.variables:
                if variable.sample_site is not None:
                    if variable.ast is None or read_paths(variable.ast) - {"tick"}:
                        unverified.append(f"{variable.sample_site} depends on state")
                    else:
                        sites.append(InputSite(variable.sample_site, variable.name, False))
                if variable.initial_value_mode in ("random_normal", "random_uniform"):
                    sites.append(InputSite(f"initial:{variable.name}", variable.name, True))
    return sites, unverified


def capture_inputs(env: ViewerWorld, sites: list[InputSite], traces: list[list[dict[str, Any]]], alive: torch.Tensor) -> None:
    """Bind actual ordered inputs to world, episode, tick and draw site. Publish no raw state."""
    if not sites:
        return
    context = env.vfs_randomness.context
    lanes = alive.nonzero().flatten().tolist()
    tick = env.global_tick
    for source in sites:
        if source.initial_only and tick != 0:
            continue
        readings = env.vfs_registry.get(source.variable, reader="engine").tolist()
        for lane in lanes:
            key = [context.training_seed, context.world_ids[lane], context.world_episode_seqs[lane], tick, source.site]
            traces[lane].append({"tick": tick, "site": source.site, "digest": canonical_hash([key, readings[lane]])})


def comparison_contract(
    compiled: CompiledUniverse, level: CompiledUniverse.LevelMetadata, sources: list[InputSite], unverified: list[str]
) -> dict[str, Any]:
    """Keep *all* declarations in the projection except the three explicitly isolated publication fields.

    Here only the presentation fields are moved. The comparison must also check that
    metadata changes are confined to variables whose actual exposure changed.
    """
    families = compiled.family_values
    variable_roster, group_roster = families["variables"], families["groups"]
    assert variable_roster is not None and group_roster is not None
    variables = variable_roster.model_dump(mode="json")
    groups = group_roster.model_dump(mode="json")
    publication: dict[str, Any] = {}
    fields: dict[str, str] = {}

    def isolate(owner: str, member: dict[str, Any]) -> None:
        if "exposed_to" not in member:
            return  # collection, with no observation fields to vary
        key = f"{owner}.{member['id']}"
        publication[key] = {field: member.pop(field, None) for field in ("exposed_to", "semantic_type", "normalization")}
        fields.update({f"{key}.{name}": canonical_hash(value) for name, value in member.items()})

    for member in variables["declarations"]:
        isolate("variables", member)
    for group in groups["groups"]:
        for member in group["members"]:
            isolate(group["name"], member)
    # Include ordering, group traits, capacity, physical state, rights, and the remaining metadata.
    projection = compiled.resume_family_hashes_for_level(level.level_name)
    projection["groups_hash"] = canonical_hash(groups)
    projection["variables_hash"] = canonical_hash(variables)
    return {
        "level": level.level_name,
        "expression_semantics": EXPRESSION_SEMANTICS_VERSION,
        "projection": projection,
        "state_fields": fields,
        "publication": publication,
        "sources": [asdict(source) for source in sources],
        "unverified_inputs": unverified,
        "execution_limits": {} if level.execution_limits is None else {limit.name: limit.value for limit in level.execution_limits},
        "vision": {"mode": level.settings.active_vision, "range": level.settings.vision_range},
    }
