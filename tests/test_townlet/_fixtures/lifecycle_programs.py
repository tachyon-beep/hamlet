"""Build runtime programs for focused tests that do not need a full config pack."""

from tests.test_townlet._fixtures.command_namespace import command_symbols
from tests.test_townlet._fixtures.spatial import no_position_reads
from tests.test_townlet.utils.builders import command_streams
from townlet.config.effects_config import EffectScope
from townlet.effects.compiler import CommandListChecker
from townlet.effects.parser import CommandParser
from townlet.effects.scheduler import Scheduler
from townlet.effects.sites import CommandSite
from townlet.environment.affordance_engine import AffordanceEngine
from townlet.items.manager import ItemManager
from townlet.universe.compilers.effects import EFFECT_HOOKS, EffectsCompiler, effect_key, interaction_pipelines
from townlet.vfs.namespace import ANY_ITEM, EFFECT_DURATION, EFFECT_PIPELINE, expression_sources
from townlet.world.expression.checked import Origin, check_expr


def _checked(commands, location, context, symbols, site):
    checked = {}

    def check(key, text, binding, namespace):
        checked[key] = check_expr(text, Origin.synthetic("<test>", key), binding, namespace)
        return checked[key].type, frozenset()

    def refuse(key, message):
        raise ValueError(f"{key}: {message}")

    CommandListChecker(symbols.namespace, check=check, refuse=refuse, locate=str, site=site).check_list(commands, location, context)
    return checked


def compile_effect_catalog(config, symbols=None):
    if symbols is None:
        symbols = command_symbols(dict.fromkeys(("energy", "health", "mood", "satiation"), "float"))
    parser = CommandParser()
    trees, checked = {}, {}
    for index, effect in enumerate(config.effect_definitions):
        context = EFFECT_PIPELINE.with_item(ANY_ITEM if effect.scope == EffectScope.ITEM else None)
        if isinstance(effect.duration, str):
            key = effect_key(index, "duration")
            checked[key] = check_expr(
                effect.duration, Origin.synthetic("<test>", key), EFFECT_DURATION.with_item(context.item), symbols.namespace
            )
        for hook in EFFECT_HOOKS:
            key = effect_key(index, hook)
            trees[key] = tuple(parser.parse_commands(getattr(effect, hook)))
            checked.update(_checked(trees[key], key, context, symbols, CommandSite.EFFECT))
    effects = EffectsCompiler()
    return effects.lower_catalog(effects.effect_metadata(config), symbols, checked, trees)


def _interaction_programs(affordances, items, symbols):
    parser = CommandParser()
    trees, checked = {}, {}
    for pipeline in interaction_pipelines("fixture", affordances, items, ()):
        trees[pipeline.location] = tuple(parser.parse_commands(pipeline.commands))
        checked.update(_checked(trees[pipeline.location], pipeline.location, pipeline.context, symbols, pipeline.site))
    return EffectsCompiler().lower_interactions(
        "fixture", affordances, items, (), symbols, source_map=None, checked=checked, commands=trees
    )


def make_item_manager(catalog, *, symbols=None, **kwargs):
    if symbols is None:
        # These unit tests exercise placement, capacity or inventory without executing hooks.
        symbols = command_symbols({})
        trees = {pipeline.location: () for pipeline in interaction_pipelines("fixture", (), catalog, ())}
        programs = EffectsCompiler().lower_interactions("fixture", (), catalog, (), symbols, source_map=None, checked={}, commands=trees)
    else:
        programs = _interaction_programs((), catalog, symbols)
    kwargs.setdefault("scheduler", Scheduler(time_enabled=True))
    return ItemManager(catalog=programs.items, **kwargs)


def make_affordance_engine(*args, command_symbols=None, **kwargs):
    """These engines run no position function: unless a test passes its own, they are built
    with agents at the origin and no affordance laid out (``no_position_reads``)."""
    num_agents = args[1] if len(args) > 1 else kwargs["num_agents"]
    for name, value in no_position_reads(num_agents).items():
        kwargs.setdefault(name, value)
    kwargs.setdefault("streams", command_streams(num_agents))
    kwargs.setdefault("scheduler", Scheduler(time_enabled=True))
    if command_symbols is None:
        programs = {}
    else:
        affordances = args[0] if args else kwargs["affordance_config"]
        programs = _interaction_programs(affordances, None, command_symbols).affordances
    return AffordanceEngine(*args, programs=programs, **kwargs)


def symbols_for_level(universe, level_name):
    level = universe.get_level(level_name)
    profiles = universe.compiled_vfs_profiles
    sources = expression_sources(() if profiles is None else (profiles.global_profile, profiles.agent_profile))
    return EffectsCompiler().build_symbols(
        variables=level.vfs_variables,
        compiled_vfs_profiles=profiles,
        expressions=sources,
        time_enabled=universe.stratum.stratum.temporal_support == "enabled",
    )
