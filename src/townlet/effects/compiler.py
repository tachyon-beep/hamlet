"""Command compiler with expression validation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from townlet.config.effects_config import EffectScope
from townlet.effects.catalog import DurationProgram, EffectCatalog
from townlet.effects.collections import COLLECTION_RESOLVERS
from townlet.effects.command_context import LET_TYPES, bind_loop_source, delay_body_context, let_names, loop_body_context, with_let
from townlet.effects.parallel import parallel_reads
from townlet.effects.schema import OBJECT_WRITES, CommandNode, CommandType
from townlet.effects.sites import CommandSite, admits
from townlet.identity import identity
from townlet.vfs.namespace import (
    ANY_ITEM,
    EFFECT_DURATION,
    EFFECT_PIPELINE,
    ExpressionSource,
    ItemBinding,
    Namespace,
    ReadContext,
    SpellingError,
    inline_expression_reads,
)
from townlet.vfs.storage_dtype import admitted_write_result_types
from townlet.world.expression.ast_nodes import ASTNode
from townlet.world.expression.checked import Expr, Origin, check_expr
from townlet.world.expression.functions import REQUIRES_RANDOM
from townlet.world.expression.proofs import calls_requiring, world_local_at_every_level
from townlet.world.expression.references import ENTITY_NAMES, RESERVED_NAMES
from townlet.world.expression.type_checker import TypeCheckError
from townlet.world.expression.types import numeric_pair_hint

__all__ = ["CommandCompileError", "CommandCompiler", "link_parallel"]

_POSITION_OPERANDS = frozenset({"random", *ENTITY_NAMES})
_REMOVAL_ORDER = "remove_item must be the last command in its list: the bound item leaves the world"


def _check_object_write(node: CommandNode, context: ReadContext, namespace: Namespace) -> None:
    """Prove the selected object's type, path and slot before any writes."""
    if context.item is None:
        raise TypeCheckError(f"{node.type.value} requires a bound item in an item pipeline or a collection loop")
    if node.type == CommandType.ATTACH and node.target not in ENTITY_NAMES:
        raise TypeCheckError("attach requires a self or target anchor")
    if node.type == CommandType.PLACE and node.position not in _POSITION_OPERANDS:
        raise TypeCheckError("place position must name self, target or random")
    if node.type not in (CommandType.INSERT, CommandType.DISCARD):
        return
    if not node.collection:
        raise TypeCheckError(f"{node.type.value} requires a collection member")
    try:
        spec = namespace.collection(node.collection, context)
    except ValueError as exc:
        raise TypeCheckError(str(exc)) from exc
    if node.slot is not None and (type(node.slot) is not int or not 0 <= node.slot < spec.capacity):
        raise TypeCheckError(f"slot {node.slot!r} outside collection {node.collection!r} of capacity {spec.capacity}")
    profiles = context.item.profiles
    if profiles is None:
        profiles = frozenset(namespace.item_groups)
    if refused := sorted(profiles.difference(spec.holds)):
        raise TypeCheckError(f"Collection {node.collection!r} does not hold all candidate groups. Incompatible groups {refused}")


class CommandCompileError(TypeCheckError):
    """A refused nested command; ``path`` is its authored position under the top-level command (``then[1].do[0]``)."""

    def __init__(self, message: str, path: tuple[str, ...]) -> None:
        super().__init__(message)
        self.path = path

    @property
    def suffix(self) -> str:
        """``path`` as a source-map key suffix (``.then[1].do[0]``)."""
        return "".join(f".{segment}" for segment in self.path)


def link_parallel(node: CommandNode, catalog: EffectCatalog | None, *, owner: str | None, item_bound: bool) -> CommandNode:
    """Link all groups in one lowered command once the complete hook catalog is known."""

    def visit(command: CommandNode, bound: bool, path: tuple[str, ...]) -> CommandNode:
        updates: dict[str, Any] = {}

        def children(nodes: Sequence[CommandNode], key: str, has_item: bool) -> tuple[CommandNode, ...]:
            return tuple(visit(child, has_item, (*path, f"{key}[{index}]")) for index, child in enumerate(nodes))

        binds_item = command.type == CommandType.SPAWN_ITEM
        if command.type == CommandType.FOR_EACH and command.collection is not None:
            binds_item = command.collection not in COLLECTION_RESOLVERS
        for field, key in (
            ("then_commands", "then"),
            ("else_commands", "else"),
            ("body", "do"),
            ("default_commands", "default"),
            ("delay_commands", "do"),
        ):
            nodes = getattr(command, field)
            if nodes:
                updates[field] = children(nodes, key, bound or binds_item)
        if command.case_asts:
            updates["case_asts"] = tuple(
                (when, children(body, f"cases[{index}].do", bound)) for index, (when, body) in enumerate(command.case_asts)
            )
        if command.type == CommandType.PARALLEL:
            branches = children(command.parallel_commands, "parallel", bound)
            try:
                reads = parallel_reads(branches, catalog, owner, bound)
            except TypeCheckError as exc:
                raise CommandCompileError(str(exc), path) from exc
            updates.update(parallel_commands=branches, parallel_reads=reads)
        return replace(command, **updates) if updates else command

    return visit(node, item_bound, ())


@dataclass(frozen=True)
class _DrawSites:
    """The logical route through one pipeline, independent of its file and list positions.

    Only equivalent operands on that route share an occurrence counter. Use the checked
    operand before inlining so a large shared expression graph is never re-expanded here.
    """

    route: str
    occurrences: Counter[str]

    def branch(self, *parts: object) -> _DrawSites:
        return _DrawSites(identity((self.route, *parts)), self.occurrences)

    def next(self, *parts: object) -> str:
        key = identity((self.route, *parts))
        ordinal = self.occurrences[key]
        self.occurrences[key] += 1
        return f"{key}/{ordinal}"

    def expression(self, role: str, expr: Expr, *parts: object) -> dict[str, str]:
        if not calls_requiring(expr.ast, REQUIRES_RANDOM):
            return {}
        return {role: self.next(role, *parts, expr.ast)}


class CommandCompiler:
    """Compile command pipelines: every path and expression resolves through the one resolver."""

    def __init__(
        self,
        namespace: Namespace,
        *,
        context: ReadContext,
        time_enabled: bool,
        expressions: Mapping[str, ExpressionSource],
    ):
        """Initialize the compiler for one pipeline.

        Args:
            namespace: The symbol table (``Namespace.of_registry`` over the compiled roster)
            context: What the pipeline's runtime serves: ``AFFORDANCE_PIPELINE`` for an
                affordance interaction (an affordance-scope read is its own row), ``.with_item(ItemBinding.of_profile(p))`` for an item
                interaction, ``EFFECT_PIPELINE`` (``.with_item(ANY_ITEM)`` when item-scoped) for an effect.
                A bare variable is read and written in the pipeline's world by its declared
                scope (S1: a world has one agent, so an agent variable is that agent's row
                wherever the pipeline runs); ``item.<x>`` names the bound item's state.
            time_enabled: Whether temporal mechanics are enabled (gates delay)
            expressions: Every compiled expression variable as a consumer reads it; a
                pure one is inlined into every expression that reads it (S4 follow-up)
        """
        self.namespace = namespace
        self.context = context
        self.time_enabled = time_enabled
        self.expressions = expressions
        self.checked: Mapping[str, Expr] | None = None
        self.begin_pipeline("engine")

    def begin_pipeline(self, *owner: str) -> None:
        """Bind one semantic owner and hook for all addresses in the command tree."""
        self._sites = _DrawSites(identity(owner), Counter())

    @classmethod
    def for_effect_scope(
        cls,
        namespace: Namespace,
        *,
        scope: EffectScope,
        time_enabled: bool,
        expressions: Mapping[str, ExpressionSource],
    ) -> CommandCompiler:
        """The compiler for an effect of ``scope``: an item-scoped effect is bound to its item."""
        return cls(
            namespace,
            context=EFFECT_PIPELINE.with_item(ANY_ITEM if scope == EffectScope.ITEM else None),
            time_enabled=time_enabled,
            expressions=expressions,
        )

    def _schema(self, context: ReadContext) -> dict[str, str]:
        return self.namespace.schema(context)

    def _resolve_write_path(self, path: str, context: ReadContext, what: str) -> str:
        """The canonical path a write lands on, or a TypeCheckError naming the spelling to use."""
        try:
            self.namespace.resolve_write(path, context)
        except SpellingError as exc:
            raise TypeCheckError(f"{what} {exc}") from exc
        return path

    def using_checked(self, checked: Mapping[str, Expr]) -> CommandCompiler:
        self.checked = checked
        return self

    def _checked(self, text: str, context: ReadContext, key: str) -> Expr:
        return self._checked_value(text, context, key, self.namespace)

    def _checked_value(self, text: str, context: ReadContext, key: str, namespace: Namespace) -> Expr:
        if self.checked is not None:
            expr = self.checked[key]
            if not expr.matches_context(context):
                raise AssertionError(f"Expression {key!r} was checked in the wrong context")
            return expr
        expr = check_expr(text, Origin.synthetic("<command>", key), context, namespace)
        if expr.rows not in {"scalar", "agent"}:
            raise TypeCheckError(f"{context.label} does not admit {expr.rows}-shaped values")
        return expr

    def _lower(self, expr: Expr) -> tuple[ASTNode, str]:
        """Inline checked profiles without reinterpreting substituted values as authored literals.

        The profile compiler proves each source's type in its own context, and
        expression_sources preserves any scalar storage conversion. The original
        expression's type, clock proofs and literal-index checks therefore stand.
        """
        try:
            ast = inline_expression_reads(expr.ast, self.expressions, consumer="a command pipeline", enclosing_depth=0)
        except SpellingError as exc:
            raise TypeCheckError(f"Expression {expr.origin.pointer} {exc}") from exc
        return ast, expr.type

    def compile_duration(self, text: str, origin: str, effect_id: str) -> DurationProgram:
        """Apply the same variable inlining as the effect's command operands."""
        expr = self._checked(text, EFFECT_DURATION.with_item(self.context.item), origin)
        ast, _ = self._lower(expr)
        draw_site = None
        if calls_requiring(expr.ast, REQUIRES_RANDOM):
            draw_site = identity(("effect", effect_id, "duration"))
        return DurationProgram(ast, f"{expr.origin.location} effect {effect_id!r} duration (positive integer ticks)", draw_site)

    def compile_command(self, node: CommandNode) -> CommandNode:
        """Compile and validate command.

        Args:
            node: CommandNode AST

        Returns:
            A command with validated, compiled expressions

        Raises:
            TypeCheckError: If path invalid or type mismatch
        """
        return self.compile_at(node, "command", self.context)

    def compile_at(self, node: CommandNode, origin: str, binding: ReadContext) -> CommandNode:
        """Compile the command at ``origin`` under ``binding`` (``binding_after`` the command before it)."""
        return link_parallel(self.lower_at(node, origin, binding), None, owner=None, item_bound=binding.item is not None)

    def lower_at(self, node: CommandNode, origin: str, binding: ReadContext) -> CommandNode:
        """Lower operands before linking. A hook can call a later definition or its own effect."""
        return self._compile_command(node, binding, origin, self._sites)

    def binding_after(self, node: CommandNode, binding: ReadContext, origin: str) -> ReadContext:
        """The binding of the command after ``node`` (authored at ``origin``) in its list: a ``let``
        binds its name for the commands after it."""
        return self._after(node, binding, origin)

    def _after(self, node: CommandNode, binding: ReadContext, origin: str) -> ReadContext:
        """The binding of the command after ``node`` (authored at ``origin``) in its list."""
        if node.type != CommandType.LET:
            return binding
        assert node.path is not None and node.value_expr is not None
        return with_let(binding, node.path, self._checked(node.value_expr, binding, f"{origin}.value").type)

    def _compile_child(self, node: CommandNode, binding: ReadContext, origin: str, segment: str, sites: _DrawSites) -> CommandNode:
        """Compile a nested command on its own; a refusal carries its authored path (``parallel[1]``)."""
        try:
            return self._compile_command(node, binding, f"{origin}.{segment}", sites)
        except CommandCompileError as exc:
            raise CommandCompileError(str(exc), (segment, *exc.path)) from exc
        except TypeCheckError as exc:
            raise CommandCompileError(str(exc), (segment,)) from exc

    def _compile_children(
        self, nodes: Sequence[CommandNode], binding: ReadContext, origin: str, segment: str, sites: _DrawSites
    ) -> list[CommandNode]:
        """Compile a nested list; a refusal carries the child's authored path (``then[1]``)."""
        compiled: list[CommandNode] = []
        for index, node in enumerate(nodes):
            child = f"{segment}[{index}]"
            try:
                if node.type == CommandType.REMOVE_ITEM and index + 1 != len(nodes):
                    raise TypeCheckError(_REMOVAL_ORDER)
                compiled.append(self._compile_command(node, binding, f"{origin}.{child}", sites))
            except CommandCompileError as exc:
                raise CommandCompileError(str(exc), (child, *exc.path)) from exc
            except TypeCheckError as exc:
                raise CommandCompileError(str(exc), (child,)) from exc
            binding = self._after(node, binding, f"{origin}.{child}")
        return compiled

    def _compile_command(self, node: CommandNode, binding: ReadContext, origin: str, sites: _DrawSites) -> CommandNode:
        node = bind_loop_source(node, self.namespace)
        if node.type in OBJECT_WRITES:
            _check_object_write(node, binding, self.namespace)
            return node
        schema = self._schema(binding)
        if node.type == CommandType.MODIFY:
            # Validate required fields are present
            if node.path is None or node.value_expr is None:
                raise TypeCheckError("MODIFY command requires both 'path' and 'value_expr'")

            path = self._resolve_write_path(node.path, binding, "MODIFY target")

            # Validate path exists
            if path not in schema:
                raise TypeCheckError(f"Path '{path}' not found in schema. Available: {list(schema.keys())}")

            # Parse and type-check value expression
            checked_expr = self._checked_value(node.value_expr, binding, f"{origin}.value", self.namespace.for_write(path))
            value_ast, value_type = self._lower(checked_expr)

            # Verify type matches target path
            target_type = schema[path]
            if value_type != target_type:
                hint = ""
                if target_type == "float":
                    hint = numeric_pair_hint(target_type, value_type)
                raise TypeCheckError(f"Type mismatch for path '{path}': expected {target_type}, got {value_type}{hint}")

            return replace(
                node, path=path, value_ast=value_ast, value_expr=None, draw_sites=sites.expression("value", checked_expr, node.type, path)
            )

        elif node.type == CommandType.LET:
            assert node.path is not None and node.value_expr is not None
            # The expression stage has refused a let whose value is not a number or a bool.
            checked_expr = self._checked(node.value_expr, binding, f"{origin}.value")
            value_ast, _ = self._lower(checked_expr)
            return replace(
                node, value_ast=value_ast, value_expr=None, draw_sites=sites.expression("value", checked_expr, node.type, node.path)
            )

        elif node.type in (CommandType.SPAWN_EFFECT, CommandType.INTERRUPT_EFFECT):
            if node.effect_id is None:
                raise TypeCheckError(f"{node.type.name} command requires 'effect_id'")
            if node.target is None and node.target_expr is None:
                raise TypeCheckError(f"{node.type.name} command requires 'target'")
            if node.type == CommandType.SPAWN_EFFECT and node.intensity is None:
                raise TypeCheckError("SPAWN_EFFECT command requires 'intensity'")
            if node.type == CommandType.INTERRUPT_EFFECT and (
                node.which not in ("all", "oldest", "newest") or node.if_absent not in ("ignore", "error")
            ):
                raise TypeCheckError("INTERRUPT_EFFECT requires a choice of instances and an absence rule")

            if isinstance(node.target, int):
                raise TypeCheckError(spawn_target_literal_refusal(str(node.target)))
            if node.target not in ENTITY_NAMES and node.target_expr:
                target_expr = self._checked(node.target_expr, binding, f"{origin}.target")
                if not target_expr.reads:
                    raise TypeCheckError(spawn_target_literal_refusal(node.target_expr))
                target_ast, target_type = self._lower(target_expr)
                if target_type not in {"int", "agent_ref", "item_ref"}:
                    raise TypeCheckError(
                        f"{node.type.value} target expression must be an int or a reference, got {target_type} for '{node.target_expr}'"
                    )

                site = node.effect_id
                if node.type == CommandType.INTERRUPT_EFFECT:
                    site = f"interrupt_effect:{node.effect_id}"
                return replace(node, target_ast=target_ast, target_expr=None, draw_sites=sites.expression("target", target_expr, site))
            return replace(node, target_expr=None)

        elif node.type == CommandType.SAMPLE:
            dist = (node.sample_distribution or "").lower()
            if not dist:
                raise TypeCheckError("SAMPLE command requires 'sample_distribution'")
            if node.sample_store_path is None:
                raise TypeCheckError("SAMPLE command requires 'sample_store_path'")
            store_path = self._resolve_write_path(node.sample_store_path, binding, "SAMPLE store_in")
            if store_path not in schema:
                raise TypeCheckError(f"Path '{store_path}' not found in schema. Available: {list(schema.keys())}")

            required_params: dict[str, tuple[str, ...]] = {
                "uniform": ("min", "max"),
                "normal": ("mean", "std"),
                "lognormal": ("mean", "std"),
                "exponential": ("rate",),
                "bernoulli": ("p",),
                "categorical": ("probs",),
            }
            if dist not in required_params:
                raise TypeCheckError(f"Unsupported sample distribution '{dist}'")

            params = node.sample_params
            if params is None:
                raise TypeCheckError(f"SAMPLE '{dist}' requires sample_params")
            missing = [p for p in required_params[dist] if p not in params]
            if missing:
                raise TypeCheckError(f"SAMPLE '{dist}' missing params: {missing}")

            target_type = schema[store_path]
            expected_type = {
                "uniform": "float",
                "normal": "float",
                "lognormal": "float",
                "exponential": "float",
                "bernoulli": "bool",
                "categorical": "int",
            }[dist]

            allowed_target_types = {expected_type}
            if dist == "bernoulli":
                allowed_target_types.add("float")
            if dist == "categorical":
                allowed_target_types.add("float")

            if target_type not in allowed_target_types:
                raise TypeCheckError(f"SAMPLE target '{store_path}' expects type {target_type}, got {expected_type}")

            param_asts: dict[str, Any] = {}
            sample_site = sites.next("sample", dist, store_path)
            draws = {"result": sample_site}
            for name, raw_val in params.items():
                if dist == "categorical" and name == "probs":
                    if not isinstance(raw_val, (list, tuple)):
                        raise TypeCheckError("categorical probs must be a list")
                    ast_list = []
                    for idx, prob in enumerate(raw_val):
                        expr = str(prob)
                        checked_expr = self._checked(expr, binding, f"{origin}.params.{name}[{idx}]")
                        if calls_requiring(checked_expr.ast, REQUIRES_RANDOM):
                            draws[f"probs[{idx}]"] = f"{sample_site}/probs/{idx}"
                        ast, prob_type = self._lower(checked_expr)
                        if prob_type not in {"int", "float"}:
                            raise TypeCheckError(f"categorical probs[{idx}] must be numeric, got {prob_type}")
                        ast_list.append(ast)
                    param_asts[name] = ast_list
                    continue

                expr = str(raw_val)
                checked_expr = self._checked(expr, binding, f"{origin}.params.{name}")
                if calls_requiring(checked_expr.ast, REQUIRES_RANDOM):
                    draws[name] = f"{sample_site}/{name}"
                ast, arg_type = self._lower(checked_expr)
                if arg_type not in {"int", "float"}:
                    raise TypeCheckError(f"SAMPLE param '{name}' must be numeric, got {arg_type}")
                param_asts[name] = ast

            return replace(node, sample_store_path=store_path, sample_param_asts=param_asts, sample_params=None, draw_sites=draws)

        elif node.type == CommandType.IF:
            # Validate required fields are present
            if node.condition_expr is None:
                raise TypeCheckError("IF command requires 'condition_expr'")

            # Validate condition is boolean
            checked_expr = self._checked(node.condition_expr, binding, f"{origin}.if")
            cond_ast, cond_type = self._lower(checked_expr)

            if cond_type != "bool":
                raise TypeCheckError(f"If condition must be bool, got {cond_type}")

            return replace(
                node,
                condition_ast=cond_ast,
                condition_expr=None,
                draw_sites=sites.expression("condition", checked_expr),
                then_commands=self._compile_children(
                    node.then_commands, binding, origin, "then", sites.branch("if", checked_expr.ast, "then")
                ),
                else_commands=self._compile_children(
                    node.else_commands, binding, origin, "else", sites.branch("if", checked_expr.ast, "else")
                ),
            )

        elif node.type == CommandType.FOR_EACH:
            # Validate required fields are present
            from townlet.effects.collections import REFUSED_COLLECTIONS

            has_collection = node.collection is not None
            has_collection_expr = node.collection_expr is not None

            if not has_collection and not has_collection_expr:
                raise TypeCheckError("FOR_EACH command requires 'collection'")

            # If an explicit collection expression is provided, parse/type-check it and
            # skip resolver validation. Otherwise, validate resolver name.
            coll_ast = None
            draws = {}
            loop = sites.branch("for_each", node.collection)
            if has_collection_expr:
                coll_expr = node.collection_expr
                assert coll_expr is not None
                checked_expr = self._checked(coll_expr, binding, f"{origin}.for_each")
                # CommandListChecker has already proved the source of a loop checked in advance.
                if self.checked is None and (refusal := loop_agent_refusal(coll_expr, checked_expr, self.namespace)) is not None:
                    raise TypeCheckError(refusal)
                coll_ast, _ = self._lower(checked_expr)
                draws = sites.expression("collection", checked_expr)
                loop = sites.branch("for_each", checked_expr.ast)
            elif has_collection:
                if node.collection in REFUSED_COLLECTIONS:
                    raise TypeCheckError(REFUSED_COLLECTIONS[node.collection])
            try:
                body_binding = loop_body_context(node, binding, self.namespace)
            except ValueError as exc:
                raise TypeCheckError(str(exc)) from exc
            nested = self._compile_children(node.body, body_binding, origin, "do", loop)
            return replace(node, collection_ast=coll_ast, collection_expr=None, body=nested, draw_sites=draws)

        elif node.type == CommandType.SWITCH:
            if node.switch_expr is None:
                raise TypeCheckError("SWITCH command requires 'switch' expression")

            checked_expr = self._checked(node.switch_expr, binding, f"{origin}.switch")
            switch_ast, switch_type = self._lower(checked_expr)
            switch = sites.branch("switch", checked_expr.ast)
            draws = sites.expression("selector", checked_expr)

            compiled_cases: list[tuple[Any, list[CommandNode]]] = []
            for case_index, (when_expr, body) in enumerate(node.cases or []):
                if when_expr is None:
                    raise TypeCheckError("SWITCH case missing 'when' expression")
                checked_expr = self._checked(when_expr, binding, f"{origin}.cases[{case_index}].when")
                when_ast, when_type = self._lower(checked_expr)
                if when_type != switch_type:
                    hint = numeric_pair_hint(switch_type, when_type)
                    raise TypeCheckError(f"SWITCH case type mismatch: switch is {switch_type}, case is {when_type}{hint}")
                if calls_requiring(checked_expr.ast, REQUIRES_RANDOM):
                    draws[f"case[{case_index}]"] = switch.next("when", checked_expr.ast)
                compiled_body = self._compile_children(
                    body, binding, origin, f"cases[{case_index}].do", switch.branch("when", checked_expr.ast)
                )
                compiled_cases.append((when_ast, compiled_body))

            return replace(
                node,
                switch_ast=switch_ast,
                switch_expr=None,
                cases=(),
                case_asts=compiled_cases,
                draw_sites=draws,
                default_commands=self._compile_children(node.default_commands, binding, origin, "default", switch.branch("default")),
            )

        elif node.type == CommandType.PARALLEL:
            branches = node.parallel_commands
            if not branches:
                raise TypeCheckError("PARALLEL command requires at least one branch")

            # Siblings can hold equal random operands. Number those draws by what each branch
            # changes, so listing the branches in another order draws the same values.
            order = sorted(range(len(branches)), key=lambda index: (sorted(_changed_names(branches[index])), identity(branches[index])))
            compiled_branches = {
                index: self._compile_child(branches[index], binding, origin, f"parallel[{index}]", sites.branch("parallel"))
                for index in order
            }
            # link_parallel checks the compiled operands and all synchronous hooks.
            return replace(node, parallel_commands=[compiled_branches[index] for index in range(len(branches))])

        elif node.type == CommandType.DELAY:
            if not self.time_enabled:
                raise TypeCheckError("delay command not allowed when time is disabled")
            if node.delay_ticks_expr is None:
                raise TypeCheckError("delay command requires ticks expression")
            if not node.delay_commands:
                raise TypeCheckError("delay command requires a non-empty do block")

            checked_expr = self._checked(node.delay_ticks_expr, binding, f"{origin}.delay")
            ticks_ast, ticks_type = self._lower(checked_expr)
            if ticks_type != "int":
                raise TypeCheckError("delay ticks expression must be int")

            # The scheduler replays the compiled children with the same target.
            return replace(
                node,
                delay_ticks_ast=ticks_ast,
                delay_ticks_expr=None,
                draw_sites=sites.expression("ticks", checked_expr),
                delay_site=checked_expr.origin.location,
                delay_commands=self._compile_children(
                    node.delay_commands, delay_body_context(binding), origin, "do", sites.branch("delay", checked_expr.ast)
                ),
            )

        elif node.type == CommandType.SPAWN_ITEM:
            if not node.item_type:
                raise TypeCheckError("SPAWN_ITEM command requires 'item_type'")
            if node.quantity is None or node.quantity < 1:
                raise TypeCheckError(f"SPAWN_ITEM '{node.item_type}' requires a declared quantity >= 1, got {node.quantity}")

            child = replace(binding, item=ItemBinding.of_profile(node.item_type))
            node = replace(
                node, body=self._compile_children(node.body, child, origin, "do", sites.branch("spawn_item", node.item_type, node.position))
            )
            # Validate position expression if provided (not simple "random"/"self"/"target")
            if node.position_expr is not None and node.position_expr not in _POSITION_OPERANDS:
                position_ast, _ = self._lower(self._checked(node.position_expr, binding, f"{origin}.position"))
                return replace(node, position_ast=position_ast, position_expr=None)
            return replace(node, position_expr=None)

        return node

    def compile_commands(self, nodes: list[CommandNode]) -> list[CommandNode]:
        """Compile list of commands.

        Args:
            nodes: List of CommandNode AST nodes

        Returns:
            Commands with validated, compiled expressions
        """
        compiled: list[CommandNode] = []
        binding = self.context
        for index, node in enumerate(nodes):
            origin = f"command[{index}]"
            if node.type == CommandType.REMOVE_ITEM and index + 1 != len(nodes):
                raise TypeCheckError(_REMOVAL_ORDER)
            compiled.append(self.compile_at(node, origin, binding))
            binding = self.binding_after(node, binding, origin)
        return compiled


def spawn_target_literal_refusal(target: str) -> str:
    """Why a constant spawn_effect target is refused (shared by the compile-time walker)."""
    return (
        f"An interrupt_effect or spawn_effect target '{target}' is a constant row index. A row is one world's entity (an agent row is its "
        "world; an item row belongs to one world), and the batch is independent worlds (S1), so in every other world "
        "it names another world's entity. Use 'self' or 'target', or an int expression over this world's state."
    )


def loop_agent_refusal(text: str, source: Expr | None, namespace: Namespace) -> str | None:
    """Why a ``for_each`` expression (None: it did not check) is not provably its own world's agent or null.

    The rule is the one for writing an ``agent_ref``.
    """
    if source is not None and source.type in admitted_write_result_types("agent_ref"):
        schema = {symbol.spelling: symbol.type for symbol in source.reads}
        if world_local_at_every_level(source.ast, "agent_ref", schema, namespace.function_facts):
            return None
    return (
        f"for_each '{text}' is not provably an agent of this world or null. The batch is independent worlds (S1), and any other "
        "value could name another world's agent. Read an agent_ref, choose between agent_ref values with where(...) or "
        "if-then-else, use all_agents, or name a declared collection."
    )


def _authored_lets(node: CommandNode, origin: str, found: dict[str, str]) -> dict[str, str]:
    """Every ``let`` in ``node`` and the lists nested in it, by name, at its first authored key."""
    if node.type == CommandType.LET and node.path is not None and node.path not in found:
        found[node.path] = f"{origin}.let"
    for suffix, body, _ in _nested(node):
        for index, child in enumerate(body):
            _authored_lets(child, f"{origin}.{suffix}[{index}]", found)
    for index, branch in enumerate(node.parallel_commands or ()):
        _authored_lets(branch, f"{origin}.parallel[{index}]", found)
    return found


def _nested(node: CommandNode) -> list[tuple[str, Sequence[CommandNode], bool]]:
    """Each command list nested in ``node`` (parallel branches aside), and whether it is delayed:
    a delayed list runs after its enclosing list has ended, so it sees none of its lets."""
    lists: list[tuple[str, Sequence[CommandNode], bool]] = [
        ("then", node.then_commands, False),
        ("else", node.else_commands, False),
        ("do", node.body, False),
        ("default", node.default_commands, False),
        ("do", node.delay_commands, True),
    ]
    lists.extend((f"cases[{index}].do", body, False) for index, (_, body) in enumerate(node.cases))
    return lists


def _changed_names(node: CommandNode) -> Iterator[str]:
    """The state, effects and item types that ``node`` and the lists nested in it name to change."""
    if node.path is not None and node.type != CommandType.LET:
        yield node.path
    yield from (name for name in (node.sample_store_path, node.effect_id, node.item_type) if name is not None)
    for _, body, _ in _nested(node):
        for child in body:
            yield from _changed_names(child)
    for branch in node.parallel_commands:
        yield from _changed_names(branch)


class CommandListChecker:
    """Check every expression operand of a command list, in order, in the binding it is read in.

    A ``let`` binds its name for the commands after it in its own list and in the lists nested in
    them (a delayed block excepted: it runs after its list has ended). ``check(key, text,
    binding, namespace)`` proves one operand against its registry target, if any, and returns its proof or None when refused,
    with the read paths ``binding`` refused; ``refuse(key, message)`` reports a refused ``let`` or
    loop source, and explains a refused read of a ``let`` name where it is not bound.
    """

    def __init__(
        self,
        namespace: Namespace,
        *,
        check: Callable[[str, str, ReadContext, Namespace], tuple[Expr | None, frozenset[str]]],
        refuse: Callable[[str, str], None],
        locate: Callable[[str], str],
        site: CommandSite,
    ) -> None:
        self.namespace = namespace
        self.check = check
        self.refuse = refuse
        self.locate = locate
        self.site = site
        # Command bodies can be discarded by the enclosing selector. Keep
        # its origin alongside the expression's own guards during checking.
        self.guards: list[tuple[str, bool] | None] = []

    def check_list(self, nodes: Sequence[CommandNode], prefix: str, binding: ReadContext) -> None:
        lets: dict[str, str] = {}
        for index, node in enumerate(nodes):
            _authored_lets(node, f"{prefix}[{index}]", lets)
        self._list(nodes, prefix, binding, lets, {})

    def _list(
        self, nodes: Sequence[CommandNode], prefix: str, binding: ReadContext, lets: Mapping[str, str], bound: Mapping[str, str]
    ) -> None:
        own = dict(bound)
        for index, node in enumerate(nodes):
            if node.type == CommandType.REMOVE_ITEM and index + 1 != len(nodes):
                self.refuse(f"{prefix}[{index}].remove_item", _REMOVAL_ORDER)
            binding = self._node(node, f"{prefix}[{index}]", binding, lets, own)

    def _node(self, node: CommandNode, origin: str, binding: ReadContext, lets: Mapping[str, str], bound: dict[str, str]) -> ReadContext:
        """Check ``node`` and its nested lists; the binding of the command after it."""
        if not admits(self.site, node.type):
            self.refuse(origin, f"{self.site.value} does not admit `{node.type.value}` commands")
        node = bind_loop_source(node, self.namespace)
        if node.type in OBJECT_WRITES:
            try:
                _check_object_write(node, binding, self.namespace)
            except TypeCheckError as exc:
                self.refuse(f"{origin}.{node.type.value}", str(exc))
        if node.type == CommandType.SPAWN_ITEM:
            if node.item_type not in self.namespace.item_groups:
                self.refuse(f"{origin}.spawn_item", f"spawn_item names undeclared item group {node.item_type!r}")
            if node.position not in _POSITION_OPERANDS:
                self.refuse(f"{origin}.position", "spawn_item position must name self, target or random")
        namespace = self.namespace
        if node.type == CommandType.MODIFY and node.path is not None:
            namespace = namespace.for_write(node.path)
        for key, text in self._operands(node, origin):
            expr = self._operand(key, text, binding, lets, namespace)
            if node.type == CommandType.FOR_EACH and (refusal := loop_agent_refusal(text, expr, namespace)) is not None:
                self.refuse(key, refusal)
        for index, (when, _) in enumerate(node.cases):
            # First-match dispatch may never reach a later test.
            if index:
                self.guards.append(None)
            self._operand(f"{origin}.cases[{index}].when", when, binding, lets, namespace)
            if index:
                self.guards.pop()
        if node.type == CommandType.LET:
            binding = self._let(node, origin, binding, lets, bound)
        for suffix, body, delayed in _nested(node):
            if not body:
                continue
            if delayed:
                self._list(body, f"{origin}.{suffix}", delay_body_context(binding), lets, {})
            else:
                child = binding
                if node.type == CommandType.FOR_EACH:
                    try:
                        child = loop_body_context(node, binding, self.namespace)
                    except ValueError as exc:
                        self.refuse(f"{origin}.for_each", str(exc))
                        continue
                elif node.type == CommandType.SPAWN_ITEM and node.item_type is not None:
                    child = replace(binding, item=ItemBinding.of_profile(node.item_type))
                if node.type == CommandType.IF:
                    self.guards.append((f"{origin}.if", suffix == "then"))
                elif node.type == CommandType.SWITCH:
                    self.guards.append(None)
                self._list(body, f"{origin}.{suffix}", child, lets, bound)
                if node.type in (CommandType.IF, CommandType.SWITCH):
                    self.guards.pop()
        for index, branch in enumerate(node.parallel_commands or ()):
            branch_origin = f"{origin}.parallel[{index}]"
            if branch.type == CommandType.LET:
                self.refuse(
                    f"{branch_origin}.let",
                    f"let '{branch.path}' is a parallel branch of its own, so no command can read it; bind it before the parallel",
                )
                continue
            self._node(branch, branch_origin, binding, lets, dict(bound))
        return binding

    def _operand(self, key: str, text: str, binding: ReadContext, lets: Mapping[str, str], namespace: Namespace) -> Expr | None:
        """Check one operand; its proof, or None when it is refused."""
        expr, refused = self.check(key, text, binding, namespace)
        for name in sorted((refused & lets.keys()) - let_names(binding)):
            self.refuse(
                key,
                f"reads '{name}', which the let at {self.locate(lets[name])} binds, but not here: a let binds its name for "
                "the commands after it in its own list and in the lists nested in them (not in a delay)",
            )
        return expr

    def _let(self, node: CommandNode, origin: str, binding: ReadContext, lets: Mapping[str, str], bound: dict[str, str]) -> ReadContext:
        assert node.path is not None and node.value_expr is not None
        name, key = node.path, f"{origin}.let"
        expr = self._operand(f"{origin}.value", node.value_expr, binding, lets, self.namespace)
        if name in bound:
            self.refuse(
                key,
                f"let '{name}' is already bound by the let at {self.locate(bound[name])}; "
                "a name is bound once in a list and the lists nested in it",
            )
        elif any(spec.kind == "agent" and name == spec.path for spec in self.namespace.collections):
            self.refuse(key, f"let '{name}' is the name of a declared collection. Choose another name.")
        elif self.namespace.variable(name) is not None:
            self.refuse(key, f"let '{name}' is the name of a declared variable; a let takes a name no variable has")
        elif name in RESERVED_NAMES or name in binding.engine or name in binding.locals:
            self.refuse(key, f"let '{name}' is a name the engine binds; a let takes a name of its own")
        elif expr is not None and expr.type not in LET_TYPES:
            self.refuse(f"{origin}.value", f"let '{name}' binds a {expr.type}; a let binds a number or a bool")
        elif expr is not None:
            bound[name] = key
            return with_let(binding, name, expr.type)
        return binding

    @staticmethod
    def _operands(node: CommandNode, origin: str) -> list[tuple[str, str]]:
        """The expression operands ``node`` itself reads (CommandParser has already separated
        literal operands: collections, entity selectors, random positions)."""
        operands = [
            ("target", node.target_expr if node.target not in ENTITY_NAMES else None),
            ("position", node.position_expr if node.position_expr not in _POSITION_OPERANDS else None),
            ("if", node.condition_expr),
            ("for_each", node.collection_expr),
            ("switch", node.switch_expr),
            ("delay", node.delay_ticks_expr),
        ]
        if node.type != CommandType.LET:
            operands.insert(0, ("value", node.value_expr))
        found = [(f"{origin}.{suffix}", text) for suffix, text in operands if text is not None]
        for name, value in (node.sample_params or {}).items():
            if (node.sample_distribution or "").lower() == "categorical" and name == "probs":
                if isinstance(value, (list, tuple)):
                    found.extend((f"{origin}.params.{name}[{index}]", str(probability)) for index, probability in enumerate(value))
            else:
                found.append((f"{origin}.params.{name}", str(value)))
        return found
