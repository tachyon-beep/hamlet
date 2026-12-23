"""Comparable held-out inputs derived from the experiment that admitted a checkpoint."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

from townlet.config.arena_config import RandomPlacement, RandomSpawn
from townlet.config.items_config import NormalSchedule, PoissonSchedule, RandomItemPlacement, TimeWindowSchedule
from townlet.config.world_roster import canonical_hash
from townlet.effects.schema import CommandNode, CommandType
from townlet.universe.compilers.legality import Predicate
from townlet.universe.inspection import possible_writers
from townlet.universe.token_hashes import compute_observation_schema_hash
from townlet.vfs.schema_hashes import EXPRESSION_SEMANTICS_VERSION
from townlet.vfs.vtc import expression_uses_draws
from townlet.world.expression.ast_nodes import ASTNode, FunctionCall, Variable, read_paths, walk_nodes
from townlet.world.expression.functions import (
    FUNCTION_SPECS,
    REQUIRES_AGENT_ROSTER,
    REQUIRES_DAY_LENGTH,
    REQUIRES_HISTORY,
    REQUIRES_RANDOM,
    REQUIRES_VARIABLE_BOUNDS,
    TEMPORAL_FUNCTIONS,
)
from townlet.world.expression.references import ENGINE_AGENT_ID

if TYPE_CHECKING:
    import torch

    from townlet.environment.viewer_world import ViewerWorld
    from townlet.universe.compiled import CompiledUniverse
    from townlet.vfs.profiles import CompiledVariable

type Reading = Literal["variable", "availability", "spawn", "placement", "items"]
type Timing = Literal["decision", "episode", "first_episode"]


@dataclass(frozen=True)
class InputSite:
    """One draw that no decision can change, and the reading that shows what it gave."""

    site: str
    reading: Reading
    #: The variable, affordance or item type that is read. None for the agent's start and the layout.
    name: str | None
    #: Read before every decision, before each episode's first one, or before the first episode's only.
    timing: Timing


def due(timing: Timing, *, episode: int, tick: int) -> bool:
    """Whether a trial that decides at ``tick`` of its ``episode`` (from 1) reads such a site first."""
    if timing == "decision":
        return True
    return tick == 0 and (timing == "episode" or episode == 1)


#: The writers that act by themselves. Any other kind acts only because of what a policy did.
_AUTONOMOUS: Final = frozenset({"rule", "sample", "formula"})
#: What a function can need without reading anything that play changes. Its arguments are checked separately.
_FIXED_NEEDS: Final = frozenset({REQUIRES_DAY_LENGTH, REQUIRES_HISTORY, REQUIRES_RANDOM, REQUIRES_VARIABLE_BOUNDS, REQUIRES_AGENT_ROSTER})


def _formulas(compiled: CompiledUniverse) -> Iterator[CompiledVariable]:
    """The world's and the agent's own variables that an expression can work out."""
    if (profiles := compiled.compiled_vfs_profiles) is not None:
        for profile in (profiles.global_profile, profiles.agent_profile):
            if profile is not None:
                yield from profile.variables


class _Play:
    """Which values a decision can change, directly or through another value, and by what route.

    A value that depends only on the clock, constants, draws and other such values, its own past
    included, follows the same course in both trials. Everything else counts as changed by play.
    """

    def __init__(self, compiled: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> None:
        self._known = {ENGINE_AGENT_ID, *(variable.id for variable in level.vfs_variables)}
        self.routes: dict[str, str] = {}
        for row in possible_writers(compiled, level.level_name):
            if row["kind"] not in _AUTONOMOUS:
                self.routes[row["variable"]] = f"{row['kind']} {row['writer']} writes {row['variable']}"
        worked_out = [
            (rule.variable_id, (rule.expression_ast, rule.condition_ast))
            for rule in level.transition_schedule.transition_rule_program.rules
        ]
        # A stop can end one trial's episode sooner, so state kept for the next one parts there.
        persistent: set[str] = set()
        if level.terminal_program.stops:
            persistent = {variable.id for variable in level.vfs_variables if variable.lifetime == "persistent"}
        for name in persistent.intersection(name for name, _ in worked_out) - self.routes.keys():
            self.routes[name] = f"{name} carries over from episodes that play can end"
        formulas = [(variable.name, (variable.ast,)) for variable in _formulas(compiled) if variable.ast is not None]
        # A formula is worked out afresh in each episode. Only a look into its past reaches the last one.
        self._carried = persistent.intersection(name for name, _ in formulas)
        found = True
        while found:
            found = False
            for name, asts in (*worked_out, *formulas):
                if name not in self.routes and (route := self.route(*asts)) is not None:
                    self.routes[name] = route
                    found = True

    def route(self, *asts: ASTNode | None) -> str | None:
        """How a decision can change what these expressions give, or None when none can."""
        for node in walk_nodes(ast for ast in asts if ast is not None):
            if isinstance(node, FunctionCall):
                if needs := sorted(set(FUNCTION_SPECS[node.function_name].requires) - _FIXED_NEEDS):
                    return f"{node.function_name}() reads {' and '.join(needs)}"
                if (
                    node.function_name in TEMPORAL_FUNCTIONS
                    and isinstance(past := node.arguments[0], Variable)
                    and past.name in self._carried
                ):
                    return f"the past of {past.name} carries over from episodes that play can end"
        for name in sorted(path for ast in asts if ast is not None for path in read_paths(ast)):
            if name in self.routes:
                return self.routes[name]
            if name not in self._known:
                return f"it reads {name}"
        return None


def input_sites(compiled: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> tuple[list[InputSite], list[str]]:
    """Every draw the level can make in its worlds, as an input both trials share or as one that play can change.

    The second list says in words what each remaining draw is and how play reaches it. The two trials
    need not meet those alike, even from one seed and a matching prefix. ``pay_draws`` lists the draws that only price what happened.
    """
    play = _Play(compiled, level)
    sites: list[InputSite] = []
    unverified: list[str] = []

    def variable(site: str, name: str, timing: Timing) -> None:
        route = play.routes.get(name)
        if route is None:
            sites.append(InputSite(site, "variable", name, timing))
        else:
            unverified.append(f"{site} draws {name}, which play can change ({route})")

    for rule in level.transition_schedule.transition_rule_program.rules:
        if rule.draw_site is not None:
            variable(rule.draw_site, rule.variable_id, "decision")
    for computed in _formulas(compiled):
        if computed.sample_site is not None:
            variable(computed.sample_site, computed.name, "decision")
    for stored in level.vfs_variables:
        if stored.initial_value_mode in ("random_normal", "random_uniform"):
            site = f"initial:{stored.id}"
            if stored.lifetime == "tick":
                variable(site, stored.id, "decision")
            elif stored.lifetime == "persistent" and stored.id in play.routes:
                # Drawn once before any play. Later episodes start from what play left.
                sites.append(InputSite(site, "variable", stored.id, "first_episode"))
            else:
                sites.append(InputSite(site, "variable", stored.id, "episode"))
    if level.arena is not None:
        arena = level.arena.arena
        if any(isinstance(entry, RandomPlacement) for entry in arena.placement.affordances.values()):
            sites.append(InputSite("arena:placement", "placement", None, "episode"))
        if isinstance(arena.spawn, RandomSpawn):
            sites.append(InputSite("arena:spawn", "spawn", None, "episode"))
    _item_draws(level, play, sites, unverified)
    for name, gate in level.legality_program.affordances:
        if isinstance(gate, Predicate) and gate.uses_draws:
            route = play.route(gate.expression.ast)
            if route is None:
                sites.append(InputSite(gate.site, "availability", name, "decision"))
            else:
                unverified.append(f"{gate.site} draws whether {name} is open, which play can change ({route})")
    for name, gate in level.legality_program.requirements:
        if isinstance(gate, Predicate) and gate.uses_draws:
            unverified.append(f"{gate.site} draws only when a policy uses {name}")
    enabled = {action.name for action in level.action_metadata.actions if action.enabled}
    for write in level.transition_schedule.action_write_program.writes:
        if write.draw_site is not None and write.action_name in enabled:
            unverified.append(f"{write.draw_site} draws {write.variable_id} only when a policy chooses {write.action_name}")
    unverified.extend(_command_draws(compiled, level, enabled))
    return sites, list(dict.fromkeys(unverified))


def _item_draws(level: CompiledUniverse.LevelMetadata, play: _Play, sites: list[InputSite], unverified: list[str]) -> None:
    """One stream serves a world's spawn rules in turn, so a draw keeps its place only until play can add one."""
    if level.spawn_program is None:
        return
    rules = level.spawn_program.items
    route = play.route(*(rule.when_ast for rule in rules))
    for rule in rules:
        schedule = rule.schedule
        places = isinstance(rule.placement, RandomItemPlacement)
        if places and rule.spawn_count:
            site = f"items:{rule.item_type}:start"
            if isinstance(schedule, TimeWindowSchedule) and schedule.start_tick > 0:
                unverified.append(f"{site} draws places at tick {schedule.start_tick}, when play can have changed the draws before it")
            elif route is not None:
                unverified.append(f"{site} draws places, which play can change ({route})")
            else:
                sites.append(InputSite(site, "items", rule.item_type, "episode"))
        if isinstance(schedule, PoissonSchedule | NormalSchedule) or (places and schedule is not None):
            unverified.append(f"items:{rule.item_type}:replacement draws once an item has gone, and play can decide when")


def _command_draws(compiled: CompiledUniverse, level: CompiledUniverse.LevelMetadata, enabled: set[str]) -> Iterator[str]:
    """Each draw a command list can make. A command runs only because of an action, so play decides all of them."""
    interactions = level.interactions
    pending: list[tuple[str, Iterable[CommandNode]]] = [
        (f"action {name}", commands) for name, commands in interactions.custom_actions.items() if name in enabled
    ]
    for name, stages in interactions.affordances.items():
        if name in level.settings.enabled_affordances:
            pending.extend((f"affordance {name}", stage) for stage in (stages.on_start, stages.per_tick, stages.on_completion))
    for item in () if interactions.items is None else interactions.items.item_types:
        pending.extend((f"item {item.id}", commands) for commands in item.programs.values())
    spawned: set[str] = set()
    while pending:
        owner, commands = pending.pop(0)
        for command in commands:
            if command.draw_sites or command.position == "random":
                named = [f" for {name}" for name in (command.path, command.sample_store_path, command.effect_id, command.item_type) if name]
                yield f"{owner} draws in a {command.type.value} command{''.join(named)}, which runs only through play"
            pending.extend((owner, nested) for nested in command.nested_lists())
            if command.type is CommandType.SPAWN_EFFECT and command.effect_id is not None and command.effect_id not in spawned:
                spawned.add(command.effect_id)
                assert compiled.compiled_effect_catalog is not None
                effect = compiled.compiled_effect_catalog.effects[command.effect_id]
                if effect.duration_program is not None and effect.duration_program.draw_site is not None:
                    yield f"effect {effect.id} draws its duration, which runs only through play"
                hooks = (effect.on_spawn, effect.on_tick, effect.on_despawn, effect.on_interrupt)
                pending.extend((f"effect {effect.id}", hook) for hook in hooks)


def pay_draws(level: CompiledUniverse.LevelMetadata) -> list[str]:
    """The draws of the reward program. They price a step after it has happened, so no world or policy meets them."""
    program = level.reward_program
    priced = [(f"drive:{term.id}:{part}", getattr(term, part)) for term in program.terms for part in ("when", "value", "weight")]
    priced.append(("learner:intrinsic.weight", program.weight))
    return [site for site, expr in priced if expr is not None and expression_uses_draws(expr.ast)]


def _read(env: ViewerWorld, source: InputSite) -> list[Any]:
    """What one source gave, one entry per world."""
    if source.reading == "spawn":
        return list(env.positions.tolist())
    if source.reading == "placement":
        layout = env.affordance_layout
        return [{name: row[slot] for name, slot in layout.slots.items()} for row in layout.positions.tolist()]
    assert source.name is not None
    if source.reading == "variable":
        return list(env.vfs_registry.get(source.name, reader="engine").tolist())
    if source.reading == "availability":
        return list(env._affordance_open_mask(source.name).tolist())
    assert env.item_manager is not None
    return [
        [item.position for item in env.item_manager.items_in_world(world) if item.item_type == source.name]
        for world in range(env.num_agents)
    ]


def capture_inputs(env: ViewerWorld, sites: list[InputSite], traces: list[list[dict[str, Any]]], alive: torch.Tensor) -> None:
    """Bind actual ordered inputs to world, episode, tick and draw site. Publish no raw state."""
    context = env.vfs_randomness.context
    lanes = alive.nonzero().flatten().tolist()
    tick = env.global_tick
    for source in sites:
        reading = [lane for lane in lanes if due(source.timing, episode=context.world_episode_seqs[lane], tick=tick)]
        if not reading:
            continue
        values = _read(env, source)
        for lane in reading:
            key = [context.training_seed, context.world_ids[lane], context.world_episode_seqs[lane], tick, source.site]
            traces[lane].append({"tick": tick, "site": source.site, "digest": canonical_hash([key, values[lane]])})


def policy_contract(level: CompiledUniverse.LevelMetadata, publication: dict[str, Any]) -> dict[str, str]:
    """What gives saved parameters their meaning: the values they read, the actions they choose from and the network they fill."""
    seen = {name: fields for name, fields in publication.items() if fields["exposed_to"]}
    vision = [level.settings.active_vision, level.settings.vision_range]
    actions = [[action.id, action.name, action.enabled] for action in level.action_metadata.actions]
    return {
        "observation": canonical_hash({"schema": compute_observation_schema_hash(level.token_spec), "published": seen, "vision": vision}),
        "actions": canonical_hash(actions),
        "network": canonical_hash(level.brain.model_dump(mode="json", include={"encoder", "memory", "head"})),
    }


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
        "policy_contract": policy_contract(level, publication),
        "sources": [asdict(source) for source in sources],
        "play_draws": unverified,
        "pay_draws": pay_draws(level),
        "execution_limits": {} if level.execution_limits is None else {limit.name: limit.value for limit in level.execution_limits},
        "vision": {"mode": level.settings.active_vision, "range": level.settings.vision_range},
    }
