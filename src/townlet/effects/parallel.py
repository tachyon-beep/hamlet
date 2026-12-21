"""Link a parallel group against the immediate effects of its lowered commands.

One branch may execute several ordered commands. Only *siblings* need
disjoint writes. A reference to a later hook, or a cycle through several
conditional hooks, has the same meaning regardless of catalog order.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence

from townlet.effects.catalog import EffectCatalog
from townlet.effects.collections import COLLECTION_RESOLVERS
from townlet.effects.schema import OBJECT_WRITES, CommandNode, CommandType
from townlet.world.expression.ast_nodes import ASTNode, Constant, FunctionCall, PathAccess, Variable, walk_nodes
from townlet.world.expression.references import COLLECTION_OPERANDS, EFFECT_LOCALS, ITEM_PREDICATES, split_collection_path
from townlet.world.expression.types import TypeCheckError


def _collection(path: str) -> str:
    # self and item may denote the same owner. Separate dynamic owners of
    # one member can only be distinguished after selection.
    return "collection:" + split_collection_path(path)[1]


def _command_operands(node: CommandNode) -> Iterator[ASTNode]:
    """Lowered operands evaluated at this command, including named expression dependencies."""
    for ast in (
        node.value_ast,
        node.condition_ast,
        node.target_ast,
        node.position_ast,
        node.collection_ast,
        node.switch_ast,
        node.delay_ticks_ast,
    ):
        if ast is not None:
            yield ast
    for when, _ in node.case_asts or ():
        yield when
    if node.sample_param_asts:
        for value in node.sample_param_asts.values():
            if isinstance(value, list | tuple):
                yield from value
            else:
                yield value


class _Branch:
    def __init__(self, catalog: EffectCatalog | None) -> None:
        self.catalog = catalog
        self.reads: set[str] = set()
        self.writes: dict[str, str] = {}
        self.resources: dict[str, str] = {}
        self._seen: set[tuple[str, str]] = set()

    def _collect_reads(self, roots: Iterable[ASTNode], path: str, owner: str | None) -> None:
        for operand in walk_nodes(roots):
            if isinstance(operand, Variable):
                if owner is not None and operand.name in EFFECT_LOCALS:
                    self.resources[f"effect:{owner}"] = path
                self.reads.add(operand.name)
            elif isinstance(operand, PathAccess):
                self.reads.add(".".join(operand.segments))
                self.resources["item lifetime"] = path
            elif isinstance(operand, FunctionCall) and operand.function_name in COLLECTION_OPERANDS:
                if operand.function_name in ITEM_PREDICATES:
                    self.resources["item position"] = path
                elif operand.function_name != "capacity":
                    # Capacity is fixed. Membership, placement and the
                    # generation of a bound item are mutable.
                    argument = operand.arguments[0]
                    assert isinstance(argument, Constant) and isinstance(argument.value, str)
                    self.resources[_collection(argument.value)] = path
                self.resources["item lifetime"] = path

    def _hooks(self, node: CommandNode, path: str) -> Iterator[tuple[str, CommandNode, str]]:
        name = node.effect_id
        if name is None or self.catalog is None or name not in self.catalog:
            raise TypeCheckError(f"{path} needs a declared effect {name!r} to determine its parallel mutations")
        effect = self.catalog.get(name)
        path = f"{path}({name})"
        self.writes[f"effect:{name}"] = path
        self.writes[f"effect slots:{effect.scope}"] = path
        if effect.scope == "item":
            self.resources["item lifetime"] = path
            # A dynamic row operand could resolve to the slot that another
            # branch just filled. Only an existing bound item is stable.
            if node.target_ast is not None:
                self.resources["item allocation"] = path

        hooks: tuple[str, ...]
        if node.type == CommandType.INTERRUPT_EFFECT:
            hooks = ("on_interrupt",)
        else:
            # Every spawn can be a fresh admission, including a renew
            # whose previous instance has already expired. A fresh ID
            # comes from one world counter shared across all scopes.
            self.writes["effect instance allocation"] = path
            if effect.duration_program is not None:
                self._collect_reads((effect.duration_program.ast,), f"{path}.duration", None)
            hooks = ("on_spawn",)
            if effect.reapply_policy in {"merge", "replace"}:
                hooks = ("on_spawn", "on_interrupt")
        for hook in hooks:
            if (name, hook) in self._seen:
                continue
            self._seen.add((name, hook))
            for index, child in enumerate(getattr(effect, hook)):
                yield f"{path}.{hook}[{index}]", child, name

    def visit(self, node: CommandNode, path: str, owner: str | None, item_bound: bool) -> None:
        if item_bound:
            # Every command list checks the bound instance before dispatch.
            self.resources["item lifetime"] = path
        pending = [(path, node, owner)]
        while pending:
            path, command, owner = pending.pop()
            kind = command.type
            path = f"{path}.{kind.value}"
            self._collect_reads(_command_operands(command), path, owner)
            if kind in {CommandType.MODIFY, CommandType.SAMPLE}:
                target = command.path
                if kind == CommandType.SAMPLE:
                    target = command.sample_store_path
                assert target is not None
                self.writes[target] = path
                if target.startswith("item."):
                    self.resources["item lifetime"] = path
            elif kind in {CommandType.SPAWN_EFFECT, CommandType.INTERRUPT_EFFECT}:
                pending.extend(self._hooks(command, path))
            elif kind in OBJECT_WRITES or kind == CommandType.SPAWN_ITEM:
                self.resources["item lifetime"] = path
                if kind in {CommandType.INSERT, CommandType.DISCARD}:
                    assert command.collection is not None
                    self.writes[_collection(command.collection)] = path
                else:
                    self.writes["item position"] = path
                if kind == CommandType.SPAWN_ITEM:
                    self.writes["item allocation"] = path
                elif kind == CommandType.REMOVE_ITEM:
                    # Removal also purges memberships, cancels owned work
                    # and retires the object's attached effects.
                    self.writes["item lifetime"] = path
            elif kind == CommandType.FOR_EACH and command.collection and command.collection not in COLLECTION_RESOLVERS:
                self.resources[_collection(command.collection)] = path
                self.resources["item lifetime"] = path
            elif kind == CommandType.DELAY:
                # The delay operand runs now. Its body belongs to the
                # delivery queue, even if the delay evaluates to zero.
                if owner is not None:
                    self.resources[f"effect:{owner}"] = path
                continue
            for name, children in (
                ("then", command.then_commands),
                ("else", command.else_commands),
                ("do", command.body),
                ("default", command.default_commands),
                ("parallel", command.parallel_commands),
            ):
                pending.extend((f"{path}.{name}[{index}]", child, owner) for index, child in enumerate(children))
            for case, (_, body) in enumerate(command.case_asts or ()):
                pending.extend((f"{path}.cases[{case}].do[{index}]", child, owner) for index, child in enumerate(body))


def parallel_reads(
    branches: Sequence[CommandNode], catalog: EffectCatalog | None, owner: str | None, item_bound: bool
) -> tuple[tuple[str, ...], ...]:
    """Find just the sibling-written paths that need an entry snapshot.

    Structural mutations such as removing an object or filling a finite
    effect store cannot be isolated by copying VFS rows. Refuse possible
    aliasing there and let an ordered program select or combine outcomes.
    """
    summaries = []
    writers: dict[str, tuple[int, str]] = {}
    for index, command in enumerate(branches):
        summary = _Branch(catalog)
        summary.visit(command, f"parallel[{index}]", owner, item_bound)
        summaries.append(summary)
        for name, path in summary.writes.items():
            if name in writers:
                raise TypeCheckError(
                    f"PARALLEL branches write the same targets ({name}): {writers[name][1]} and {path}. "
                    "Combine the results in one authored write or use an ordered list."
                )
            writers[name] = (index, path)
    snapshots = []
    for index, summary in enumerate(summaries):
        for name, path in summary.resources.items():
            if name in writers and writers[name][0] != index:
                raise TypeCheckError(
                    f"PARALLEL branch {path} depends on {name} changed by {writers[name][1]}. "
                    "Use an ordered list for structural dependencies."
                )
        snapshots.append(tuple(sorted(name for name in summary.reads if name in writers and writers[name][0] != index)))
    return tuple(snapshots)
