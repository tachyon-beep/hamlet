#!/usr/bin/env python3
"""Report how each required field of one declaration family is consumed.

This is a prototype report, not a gate: it always exits 0 when the analysis
completes. It reads Python source only. It never imports the code it scans.

For each required field of a family's declaration classes the report gives one
of three classes:

    behavioural             some read reaches a branch test, a sort key, or a
                            call outside the scan root (assumed to compute)
    identity/metadata only  every read ends in a message, a log call, or a
                            declared identity or telemetry sink
    none                    no read reaches any of the above

How a read is traced (static AST analysis plus a small declared registry):

    types    Each local name gets a class from parameter and variable
             annotations, constructors, ``model_validate``, annotated function
             returns, class field annotations and loops over typed sequences.
             ``x.field`` counts as a read of ``Class.field`` only when ``x``
             has a class.
    values   A read value is followed through local names, containers,
             f-strings, call arguments (into the callee's parameter) and
             returns (back to the caller).
    hops     A value passed to a class constructor, or assigned to an
             attribute, continues at every typed read of that class field.
             This is how a field copied into a compiled product under another
             name is followed.
    sinks    The family registry names the functions that hash or publish
             whole values by reflection, which the tracer cannot follow.

What it cannot see is listed per field as open items: same-name reads on
receivers with no inferred class, whole objects handed to untyped code, and
string-keyed access. See README-required-field-consumers.md.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import json
import pathlib
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass

BEHAVIOURAL = "behavioural"
METADATA_ONLY = "identity/metadata only"
NONE = "none"

#: Evidence that a value can change what runs.
BEHAVIOURAL_KINDS = frozenset({"control", "order", "opaque"})
#: Evidence that a value is only recorded, named or reported.
METADATA_KINDS = frozenset({"message", "log", "identity", "telemetry", "display"})
#: Kinds a registry entry may assign to a declared sink.
DECLARABLE_KINDS = frozenset({"identity", "telemetry", "display", "message"})

MAX_ROUNDS = 12

# A label names one source of a value: ("field", class id, field) or
# ("param", function key, parameter). Each has a text variant ("tfield", "tparam")
# that stands for the value once it has been formatted into a string. A source
# emits both, so the text variant follows the value everywhere except through a
# test for None, which says nothing about the content of a formatted message.
Label = tuple[str, str, str]
Taint = frozenset[Label]
EMPTY: Taint = frozenset()
_TEXT_VARIANT = {"field": "tfield", "param": "tparam", "tfield": "tfield", "tparam": "tparam"}

# (kind, detail, path, line)
Sink = tuple[str, str, str, int]

_SEQUENCE_NAMES = frozenset(
    {
        "list",
        "set",
        "frozenset",
        "Sequence",
        "MutableSequence",
        "Iterable",
        "Iterator",
        "Collection",
        "AbstractSet",
        "Set",
        "FrozenSet",
        "List",
        "Generator",
        "deque",
    }
)
_MAPPING_NAMES = frozenset({"dict", "Mapping", "MutableMapping", "Dict", "defaultdict", "OrderedDict", "MappingProxyType"})
_WRAPPER_NAMES = frozenset({"Optional", "Annotated", "Final", "ClassVar", "SkipJsonSchema", "Required", "NotRequired"})
_VALIDATING_CONSTRUCTORS = frozenset({"model_validate", "model_validate_json", "model_construct", "parse_obj"})
_COPY_SEQUENCE_CALLS = frozenset({"list", "tuple", "set", "frozenset", "sorted", "reversed", "iter"})
_PASS_THROUGH_CALLS = frozenset(
    {
        "len",
        "min",
        "max",
        "sum",
        "any",
        "all",
        "abs",
        "int",
        "float",
        "bool",
        "dict",
        "round",
        "range",
        "isinstance",
        "issubclass",
        "type",
        "hash",
        "id",
        "next",
        "enumerate",
        "zip",
        "map",
        "filter",
        "cast",
        "divmod",
        "pow",
        "callable",
    }
)
_TEXT_CALLS = frozenset({"str", "repr", "format", "ascii"})
_ORDERING_CALLS = frozenset({"sorted", "min", "max"})
_REFLECTION_CALLS = frozenset({"getattr", "vars", "asdict", "astuple", "fields", "hasattr", "setattr"})
_REFLECTION_METHODS = frozenset({"model_dump", "model_dump_json", "dict", "json", "model_fields_set"})
_MUTATORS = frozenset({"append", "add", "extend", "update", "insert", "appendleft", "setdefault"})
_LOG_METHODS = frozenset({"debug", "info", "warning", "error", "exception", "critical", "log", "warn"})
_LOG_RECEIVERS = frozenset({"logger", "log", "logging", "_logger", "LOGGER", "_log", "warnings"})


# --------------------------------------------------------------------------- types


@dataclass(frozen=True)
class Ty:
    """An inferred static type: a set of classes, a sequence, a mapping or a fixed tuple."""

    kind: str
    classes: frozenset[str]
    items: tuple[Ty | None, ...]


def _cls(*names: str) -> Ty:
    return Ty("cls", frozenset(names), ())


def _seq(element: Ty | None) -> Ty:
    return Ty("seq", frozenset(), (element,))


def _map(value: Ty | None) -> Ty:
    return Ty("map", frozenset(), (value,))


def _tuple(items: Sequence[Ty | None]) -> Ty:
    return Ty("tuple", frozenset(), tuple(items))


def merge_ty(first: Ty | None, second: Ty | None) -> Ty | None:
    """The union of two inferred types; a kind mismatch keeps the first."""
    if first is None:
        return second
    if second is None or first == second:
        return first
    if first.kind != second.kind:
        return first
    if first.kind == "cls":
        return Ty("cls", first.classes | second.classes, ())
    if len(first.items) != len(second.items):
        return first
    return Ty(first.kind, frozenset(), tuple(merge_ty(a, b) for a, b in zip(first.items, second.items)))


def element_of(ty: Ty | None) -> Ty | None:
    """What iterating a value of this type yields."""
    if ty is None:
        return None
    if ty.kind == "seq":
        return ty.items[0]
    if ty.kind == "tuple":
        element: Ty | None = None
        for item in ty.items:
            element = merge_ty(element, item)
        return element
    return None


def classes_in(ty: Ty | None) -> frozenset[str]:
    """Every class named anywhere inside an inferred type."""
    if ty is None:
        return frozenset()
    found = set(ty.classes)
    for item in ty.items:
        found |= classes_in(item)
    return frozenset(found)


def as_text(taint: Iterable[Label]) -> Taint:
    return frozenset((_TEXT_VARIANT[label[0]], label[1], label[2]) for label in taint)


def is_text(label: Label) -> bool:
    return label[0] in {"tfield", "tparam"}


def source(kind: str, owner: str, name: str) -> Taint:
    """A value read from a field or a parameter, with its text variant."""
    return frozenset({(kind, owner, name), (_TEXT_VARIANT[kind], owner, name)})


# --------------------------------------------------------------------------- index


@dataclass
class FieldInfo:
    name: str
    annotation: ast.expr | None
    required: bool
    identity: bool
    declared: bool
    lineno: int


@dataclass
class FunctionInfo:
    key: str
    path: str
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Module
    owner: str | None
    is_property: bool
    binds_first: bool
    name: str


@dataclass
class ClassInfo:
    cid: str
    name: str
    path: str
    node: ast.ClassDef
    fields: dict[str, FieldInfo]
    methods: dict[str, FunctionInfo]


@dataclass
class ModuleInfo:
    path: str
    dotted: str
    tree: ast.Module
    imports: dict[str, tuple[str, str]]
    classes: dict[str, str]
    functions: dict[str, FunctionInfo]
    aliases: dict[str, ast.expr]


def _is_builtin_exception(name: str) -> bool:
    candidate = getattr(builtins, name, None)
    return isinstance(candidate, type) and issubclass(candidate, BaseException)


def _call_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _marks_identity_false(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Dict):
            for key, value in zip(child.keys, child.values):
                if isinstance(key, ast.Constant) and key.value == "identity" and isinstance(value, ast.Constant) and value.value is False:
                    return True
    return False


def _field_call_supplies_default(call: ast.Call) -> bool:
    if any(keyword.arg in {"default", "default_factory"} for keyword in call.keywords):
        return True
    if call.args:
        first = call.args[0]
        return not (isinstance(first, ast.Constant) and first.value is Ellipsis)
    return False


def _annotation_supplies_default(annotation: ast.expr) -> bool:
    for child in ast.walk(annotation):
        if isinstance(child, ast.Call) and _call_name(child.func) in {"Field", "field"} and _field_call_supplies_default(child):
            return True
    return False


def field_is_required(statement: ast.AnnAssign) -> bool:
    """Whether a class-body annotation declares a field the author must write."""
    value = statement.value
    if value is None:
        return not _annotation_supplies_default(statement.annotation)
    if isinstance(value, ast.Constant) and value.value is Ellipsis:
        return True
    if isinstance(value, ast.Call) and _call_name(value.func) in {"Field", "field"}:
        return not _field_call_supplies_default(value)
    return False


def _is_classvar(annotation: ast.expr) -> bool:
    target = annotation.value if isinstance(annotation, ast.Subscript) else annotation
    return _call_name(target) == "ClassVar"


def _decorator_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names: set[str] = set()
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        name = _call_name(target)
        if name is not None:
            names.add(name)
    return names


class Program:
    """Every module, class and function under one scan root."""

    def __init__(self, scan_root: pathlib.Path) -> None:
        self.scan_root = scan_root
        self.modules: dict[str, ModuleInfo] = {}
        self.by_dotted: dict[str, ModuleInfo] = {}
        self.classes: dict[str, ClassInfo] = {}
        self.class_names: dict[str, list[str]] = {}
        self.function_names: dict[str, list[FunctionInfo]] = {}
        self.functions: dict[str, FunctionInfo] = {}
        self.attr_types: dict[tuple[str, str], Ty | None] = {}
        self.units: list[FunctionInfo] = []
        package_root = scan_root.parent
        for file in sorted(scan_root.rglob("*.py")):
            relative = file.relative_to(scan_root).as_posix()
            dotted = ".".join(file.relative_to(package_root).with_suffix("").parts)
            if dotted.endswith(".__init__"):
                dotted = dotted[: -len(".__init__")]
            tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
            module = ModuleInfo(relative, dotted, tree, {}, {}, {}, {})
            self.modules[relative] = module
            self.by_dotted[dotted] = module
        duplicated = self._duplicated_class_names()
        for module in self.modules.values():
            self._index_module(module, duplicated)
        for info in list(self.classes.values()):
            self._index_assigned_attributes(info)

    def _duplicated_class_names(self) -> frozenset[str]:
        seen: dict[str, int] = {}
        for module in self.modules.values():
            for node in ast.walk(module.tree):
                if isinstance(node, ast.ClassDef):
                    seen[node.name] = seen.get(node.name, 0) + 1
        return frozenset(name for name, count in seen.items() if count > 1)

    def _index_module(self, module: ModuleInfo, duplicated: frozenset[str]) -> None:
        package = module.dotted.split(".")
        if not module.path.endswith("__init__.py"):
            package = package[:-1]
        for node in ast.walk(module.tree):
            if isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    anchor = package[: len(package) - (node.level - 1)]
                    base = ".".join([*anchor, base]) if base else ".".join(anchor)
                for alias in node.names:
                    module.imports[alias.asname or alias.name] = (base, alias.name)
        top = FunctionInfo(f"{module.path}::<module>", module.path, module.tree, None, False, False, "<module>")
        self.units.append(top)
        self._index_body(module, module.tree.body, None, "", duplicated)

    def _index_body(
        self, module: ModuleInfo, body: Sequence[ast.stmt], owner: ClassInfo | None, prefix: str, duplicated: frozenset[str]
    ) -> None:
        for statement in body:
            if isinstance(statement, ast.ClassDef):
                cid = f"{statement.name}@{module.path}" if statement.name in duplicated else statement.name
                if prefix:
                    cid = f"{prefix}{cid}"
                info = ClassInfo(cid, statement.name, module.path, statement, {}, {})
                self.classes[cid] = info
                self.class_names.setdefault(statement.name, []).append(cid)
                if owner is None:
                    module.classes[statement.name] = cid
                for member in statement.body:
                    if isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name) and not _is_classvar(member.annotation):
                        info.fields[member.target.id] = FieldInfo(
                            member.target.id,
                            member.annotation,
                            field_is_required(member),
                            not _marks_identity_false(member),
                            True,
                            member.lineno,
                        )
                self._index_body(module, statement.body, info, f"{cid}.", duplicated)
            elif isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
                decorators = _decorator_names(statement)
                qualified = f"{prefix}{statement.name}"
                function = FunctionInfo(
                    f"{module.path}::{qualified}",
                    module.path,
                    statement,
                    None if owner is None else owner.cid,
                    bool(decorators & {"property", "cached_property"}),
                    owner is not None and "staticmethod" not in decorators,
                    statement.name,
                )
                self.functions[function.key] = function
                self.units.append(function)
                if owner is None:
                    module.functions[statement.name] = function
                    self.function_names.setdefault(statement.name, []).append(function)
                elif statement.name not in owner.methods:
                    owner.methods[statement.name] = function
            elif isinstance(statement, ast.TypeAlias) and isinstance(statement.name, ast.Name) and owner is None:
                module.aliases[statement.name.id] = statement.value
            elif isinstance(statement, ast.If | ast.Try) and owner is None:
                # ``if TYPE_CHECKING:`` and guarded definitions still define module names.
                nested: list[ast.stmt] = list(statement.body)
                nested.extend(statement.orelse)
                self._index_body(module, nested, owner, prefix, duplicated)

    def _index_assigned_attributes(self, info: ClassInfo) -> None:
        """Attributes a method assigns on ``self`` are fields a later read can resolve."""
        for method in info.methods.values():
            if not method.binds_first or not isinstance(method.node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            arguments = method.node.args.posonlyargs + method.node.args.args
            if not arguments:
                continue
            receiver = arguments[0].arg
            for node in ast.walk(method.node):
                targets: list[tuple[ast.expr, ast.expr | None]] = []
                if isinstance(node, ast.Assign):
                    targets = [(target, None) for target in node.targets]
                elif isinstance(node, ast.AnnAssign):
                    targets = [(node.target, node.annotation)]
                elif isinstance(node, ast.AugAssign):
                    targets = [(node.target, None)]
                for target, annotation in targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == receiver
                        and target.attr not in info.fields
                    ):
                        info.fields[target.attr] = FieldInfo(target.attr, annotation, False, True, False, node.lineno)

    def index_accessors(self, accessors: Mapping[str, int]) -> None:
        """A class attribute built by a registered descriptor reads as the class the descriptor names."""
        for info in self.classes.values():
            module = self.modules[info.path]
            for member in info.node.body:
                if not (isinstance(member, ast.Assign) and len(member.targets) == 1 and isinstance(member.targets[0], ast.Name)):
                    continue
                value = member.value
                name = _call_name(value.func) if isinstance(value, ast.Call) else None
                found = None if name is None else self.resolve(module, name, 0)
                if found is None or found[0] != "class" or found[1] not in accessors:
                    continue
                assert isinstance(value, ast.Call)
                position = accessors[str(found[1])]
                if position < len(value.args) and member.targets[0].id not in info.fields:
                    info.fields[member.targets[0].id] = FieldInfo(
                        member.targets[0].id, value.args[position], False, True, False, member.lineno
                    )

    # ----- name resolution

    def resolve(self, module: ModuleInfo, name: str, depth: int) -> tuple[str, object] | None:
        """A module-level name as ("class", id), ("function", info) or ("alias", (module, expr))."""
        if name in module.classes:
            return "class", module.classes[name]
        if name in module.functions:
            return "function", module.functions[name]
        if name in module.aliases:
            return "alias", (module, module.aliases[name])
        if name in module.imports and depth < 8:
            dotted, original = module.imports[name]
            target = self.by_dotted.get(dotted)
            if target is not None:
                found = self.resolve(target, original, depth + 1)
                if found is not None:
                    return found
        candidates = self.class_names.get(name, [])
        if len(candidates) == 1:
            return "class", candidates[0]
        functions = self.function_names.get(name, [])
        if len(functions) == 1 and name not in module.imports:
            return "function", functions[0]
        return None

    def bases_of(self, cid: str) -> list[str]:
        info = self.classes[cid]
        module = self.modules[info.path]
        bases: list[str] = []
        for base in info.node.bases:
            name = _call_name(base.value if isinstance(base, ast.Subscript) else base)
            if name is None:
                continue
            found = self.resolve(module, name, 0)
            if found is not None and found[0] == "class" and found[1] != cid:
                bases.append(str(found[1]))
        return bases

    def lineage(self, cid: str) -> list[str]:
        """The class followed by its indexed bases, nearest first."""
        order: list[str] = []
        pending = [cid]
        while pending:
            current = pending.pop(0)
            if current in order:
                continue
            order.append(current)
            pending.extend(self.bases_of(current))
        return order

    def find_field(self, cid: str, name: str) -> tuple[str, FieldInfo] | None:
        for owner in self.lineage(cid):
            field = self.classes[owner].fields.get(name)
            if field is not None:
                return owner, field
        return None

    def find_method(self, cid: str, name: str) -> FunctionInfo | None:
        for owner in self.lineage(cid):
            method = self.classes[owner].methods.get(name)
            if method is not None:
                return method
        return None

    def constructor_fields(self, cid: str) -> list[tuple[str, FieldInfo]]:
        """Declared fields in positional order: bases first, then the class."""
        ordered: dict[str, tuple[str, FieldInfo]] = {}
        for owner in reversed(self.lineage(cid)):
            for name, field in self.classes[owner].fields.items():
                if field.declared:
                    ordered[name] = (owner, field)
        return list(ordered.values())

    def is_exception(self, cid: str) -> bool:
        for owner in self.lineage(cid):
            for base in self.classes[owner].node.bases:
                name = _call_name(base)
                if name is not None and _is_builtin_exception(name):
                    return True
        return False

    # ----- annotations

    def annotation_ty(self, node: ast.expr | None, module: ModuleInfo, depth: int) -> Ty | None:
        if node is None or depth > 12:
            return None
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                try:
                    parsed = ast.parse(node.value, mode="eval")
                except SyntaxError:
                    return None
                return self.annotation_ty(parsed.body, module, depth + 1)
            return None
        if isinstance(node, ast.Name | ast.Attribute):
            name = _call_name(node)
            assert name is not None
            found = self.resolve(module, name, 0)
            if found is None:
                return None
            if found[0] == "class":
                return _cls(str(found[1]))
            if found[0] == "alias":
                alias_module, alias_value = found[1]  # type: ignore[misc]
                return self.annotation_ty(alias_value, alias_module, depth + 1)
            return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return merge_ty(self.annotation_ty(node.left, module, depth + 1), self.annotation_ty(node.right, module, depth + 1))
        if isinstance(node, ast.Subscript):
            base = _call_name(node.value)
            parts = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
            if base in _WRAPPER_NAMES:
                return self.annotation_ty(parts[0], module, depth + 1)
            if base == "Union":
                union: Ty | None = None
                for part in parts:
                    union = merge_ty(union, self.annotation_ty(part, module, depth + 1))
                return union
            if base in {"tuple", "Tuple"}:
                if len(parts) == 2 and isinstance(parts[1], ast.Constant) and parts[1].value is Ellipsis:
                    return _seq(self.annotation_ty(parts[0], module, depth + 1))
                return _tuple([self.annotation_ty(part, module, depth + 1) for part in parts])
            if base in _SEQUENCE_NAMES:
                return _seq(self.annotation_ty(parts[0], module, depth + 1))
            if base in _MAPPING_NAMES and len(parts) == 2:
                return _map(self.annotation_ty(parts[1], module, depth + 1))
        return None

    def field_ty(self, owner: str, field: FieldInfo) -> Ty | None:
        info = self.classes[owner]
        declared = self.annotation_ty(field.annotation, self.modules[info.path], 0)
        if declared is not None:
            return declared
        return self.attr_types.get((owner, field.name))

    def return_ty(self, function: FunctionInfo) -> Ty | None:
        if isinstance(function.node, ast.Module):
            return None
        return self.annotation_ty(function.node.returns, self.modules[function.path], 0)


# --------------------------------------------------------------------------- analysis


@dataclass(frozen=True)
class Registry:
    """Declared knowledge the tracer cannot derive.

    ``sinks`` maps a function key (``<path under the scan root>::<qualified name>``)
    or a class id to the kind of consumer it is. A value passed to a declared sink
    is not followed into it, and a typed object passed to one counts as a read of
    every field of its class (an identity sink skips fields marked ``identity: False``).

    ``accessors`` maps the class id of a descriptor to the position of the constructor
    argument that names the class an instance read returns: with
    ``{"OptionalConfig": 1}``, ``rules = OptionalConfig("rules", RulesConfig)`` in a class
    body makes ``level.rules`` a ``RulesConfig``.
    """

    sinks: Mapping[str, str]
    accessors: Mapping[str, int]


@dataclass
class Findings:
    sinks: dict[Label, set[Sink]]
    call_sites: dict[str, int]
    typed_reads: dict[tuple[str, str], set[tuple[str, int]]]
    untyped_reads: dict[str, set[tuple[str, int]]]
    escapes: dict[str, set[tuple[str, int, str]]]

    @staticmethod
    def empty() -> Findings:
        return Findings({}, {}, {}, {}, {})


@dataclass
class Summaries:
    """What each function returns, as one set and, for tuple returns, per position."""

    flat: dict[str, Taint]
    positions: dict[str, tuple[Taint, ...]]


class _Unit:
    """One pass over one function body: infer local types, follow values, record sinks."""

    def __init__(self, program: Program, registry: Registry, function: FunctionInfo, summaries: Summaries, out: Findings) -> None:
        self.program = program
        self.registry = registry
        self.function = function
        self.module = program.modules[function.path]
        self.summaries = summaries
        self.out = out
        self.env: dict[str, Ty | None] = {}
        self.taint: dict[str, set[Label]] = {}
        self.nested: set[str] = set()
        self.return_targets: list[str] = []
        self.returned: set[Label] = set()
        self.returned_parts: list[tuple[Taint, ...] | None] = []
        # Per-position values of the tuple literals and tuple-returning calls evaluated so far.
        self.parts: dict[int, tuple[Taint, ...]] = {}

    # ----- recording

    def sink(self, taint: Iterable[Label], kind: str, detail: str, node: ast.AST) -> None:
        line = getattr(node, "lineno", 0)
        for label in taint:
            self.out.sinks.setdefault(label, set()).add((kind, detail, self.function.path, line))

    def flow(self, taint: Iterable[Label], kind: str, detail: str, node: ast.AST) -> None:
        """A hop into a field or a parameter: a value continues as the value, text as the text."""
        labels = list(taint)
        self.sink([label for label in labels if not is_text(label)], kind, detail, node)
        self.sink([label for label in labels if is_text(label)], f"t{kind}", detail, node)

    def run(self) -> tuple[Taint, tuple[Taint, ...] | None]:
        node = self.function.node
        if isinstance(node, ast.Module):
            body = [
                statement for statement in node.body if not isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            ]
        else:
            self.bind_parameters(node.args, self.function.binds_first, True)
            body = node.body
        for _ in range(2):
            self.returned_parts = []
            self.block(body)
        returned = frozenset(self.returned)
        self.sink(returned, "return", self.function.key, node)
        return returned, merge_positions(self.returned_parts)

    def bind_parameters(self, arguments: ast.arguments, binds_first: bool, labelled: bool) -> None:
        ordered = arguments.posonlyargs + arguments.args
        every = [*ordered, *arguments.kwonlyargs]
        if arguments.vararg is not None:
            every.append(arguments.vararg)
        if arguments.kwarg is not None:
            every.append(arguments.kwarg)
        for index, argument in enumerate(every):
            ty = self.program.annotation_ty(argument.annotation, self.module, 0)
            if index == 0 and binds_first and self.function.owner is not None and argument in ordered:
                ty = _cls(self.function.owner)
            self.env[argument.arg] = merge_ty(self.env.get(argument.arg), ty)
            if labelled:
                self.taint.setdefault(argument.arg, set()).update(source("param", self.function.key, argument.arg))

    # ----- statements

    def block(self, statements: Sequence[ast.stmt]) -> None:
        for statement in statements:
            self.statement(statement)

    def statement(self, node: ast.stmt) -> None:
        if isinstance(node, ast.Assign):
            ty, taint = self.ev(node.value)
            parts = self.parts.get(id(node.value))
            for target in node.targets:
                if (
                    parts is not None
                    and isinstance(target, ast.Tuple | ast.List)
                    and len(target.elts) == len(parts)
                    and not any(isinstance(element, ast.Starred) for element in target.elts)
                ):
                    # ``name, refusal = resolve(...)``: each target takes its own position's value.
                    for index, element in enumerate(target.elts):
                        positional_ty = ty.items[index] if ty is not None and ty.kind == "tuple" and index < len(ty.items) else None
                        self.bind(element, positional_ty, parts[index])
                else:
                    self.bind(target, ty, taint)
        elif isinstance(node, ast.AnnAssign):
            declared = self.program.annotation_ty(node.annotation, self.module, 0)
            ty, taint = (None, EMPTY) if node.value is None else self.ev(node.value)
            self.bind(node.target, declared if declared is not None else ty, taint)
        elif isinstance(node, ast.AugAssign):
            _, taint = self.ev(node.value)
            self.bind(node.target, None, taint)
        elif isinstance(node, ast.For | ast.AsyncFor):
            ty, taint = self.ev(node.iter)
            self.bind(node.target, element_of(ty), taint)
            self.block(node.body)
            self.block(node.orelse)
        elif isinstance(node, ast.While):
            self.sink(self.ev(node.test)[1], "control", "loop test", node.test)
            self.block(node.body)
            self.block(node.orelse)
        elif isinstance(node, ast.If):
            self.sink(self.ev(node.test)[1], "control", "branch test", node.test)
            self.block(node.body)
            self.block(node.orelse)
        elif isinstance(node, ast.With | ast.AsyncWith):
            for item in node.items:
                ty, taint = self.ev(item.context_expr)
                if item.optional_vars is not None:
                    self.bind(item.optional_vars, ty, taint)
            self.block(node.body)
        elif isinstance(node, ast.Return):
            if node.value is not None:
                _, taint = self.ev(node.value)
                if self.return_targets:
                    self.taint.setdefault(self.return_targets[-1], set()).update(taint)
                else:
                    self.returned.update(taint)
                    self.returned_parts.append(self.parts.get(id(node.value)))
        elif isinstance(node, ast.Raise):
            if node.exc is not None:
                self.sink(self.ev(node.exc)[1], "message", "raised", node)
            if node.cause is not None:
                self.ev(node.cause)
        elif isinstance(node, ast.Assert):
            self.sink(self.ev(node.test)[1], "control", "assert test", node.test)
            if node.msg is not None:
                self.sink(self.ev(node.msg)[1], "message", "assert message", node.msg)
        elif isinstance(node, ast.Expr):
            self.ev(node.value)
        elif isinstance(node, ast.Try):
            self.block(node.body)
            for handler in node.handlers:
                if handler.name is not None:
                    self.env[handler.name] = merge_ty(self.env.get(handler.name), self.program.annotation_ty(handler.type, self.module, 0))
                self.block(handler.body)
            self.block(node.orelse)
            self.block(node.finalbody)
        elif isinstance(node, ast.Match):
            self.sink(self.ev(node.subject)[1], "control", "match subject", node.subject)
            for case in node.cases:
                if case.guard is not None:
                    self.sink(self.ev(case.guard)[1], "control", "match guard", case.guard)
                self.block(case.body)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            # A nested function shares the enclosing names; its result is held under its own name.
            self.nested.add(node.name)
            self.bind_parameters(node.args, False, False)
            self.return_targets.append(node.name)
            self.block(node.body)
            self.return_targets.pop()
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                self.ev(target)

    def bind(self, target: ast.expr, ty: Ty | None, taint: Taint) -> None:
        if isinstance(target, ast.Name):
            self.env[target.id] = merge_ty(self.env.get(target.id), ty)
            self.taint.setdefault(target.id, set()).update(taint)
        elif isinstance(target, ast.Tuple | ast.List):
            for index, element in enumerate(target.elts):
                inner = element.value if isinstance(element, ast.Starred) else element
                if ty is not None and ty.kind == "tuple" and index < len(ty.items) and not isinstance(element, ast.Starred):
                    self.bind(inner, ty.items[index], taint)
                else:
                    self.bind(inner, element_of(ty), taint)
        elif isinstance(target, ast.Attribute):
            receiver, _ = self.ev(target.value)
            if receiver is not None and receiver.kind == "cls":
                for cid in sorted(receiver.classes):
                    found = self.program.find_field(cid, target.attr)
                    if found is None:
                        continue
                    owner, field = found
                    self.flow(taint, "product", f"{owner}.{field.name}", target)
                    if field.annotation is None and ty is not None:
                        key = (owner, field.name)
                        self.program.attr_types[key] = merge_ty(self.program.attr_types.get(key), ty)
        elif isinstance(target, ast.Subscript):
            _, index_taint = self.ev(target.slice)
            root = _root_name(target.value)
            if root is not None:
                self.taint.setdefault(root, set()).update(taint | index_taint)
        elif isinstance(target, ast.Starred):
            self.bind(target.value, ty, taint)

    # ----- expressions

    def ev(self, node: ast.expr | None) -> tuple[Ty | None, Taint]:
        if node is None or isinstance(node, ast.Constant):
            return None, EMPTY
        if isinstance(node, ast.Name):
            return self.env.get(node.id), frozenset(self.taint.get(node.id, ()))
        if isinstance(node, ast.Attribute):
            return self.attribute(node)
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.JoinedStr):
            return None, as_text(self.union(node.values))
        if isinstance(node, ast.FormattedValue):
            return None, self.union([node.value, node.format_spec])
        if isinstance(node, ast.IfExp):
            _, test = self.ev(node.test)
            body_ty, body = self.ev(node.body)
            else_ty, orelse = self.ev(node.orelse)
            return merge_ty(body_ty, else_ty), test | body | orelse
        if isinstance(node, ast.BoolOp):
            ty: Ty | None = None
            taint: Taint = EMPTY
            for value in node.values:
                value_ty, value_taint = self.ev(value)
                ty = merge_ty(ty, value_ty)
                taint |= value_taint
            return ty, taint
        if isinstance(node, ast.BinOp):
            taint = self.union([node.left, node.right])
            if isinstance(node.op, ast.Mod) and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
                return None, as_text(taint)
            return None, taint
        if isinstance(node, ast.UnaryOp):
            return None, self.ev(node.operand)[1]
        if isinstance(node, ast.Compare):
            return None, self.compare(node)
        if isinstance(node, ast.Subscript):
            base_ty, base_taint = self.ev(node.value)
            _, index_taint = self.ev(node.slice)
            item: Ty | None = None
            if base_ty is not None:
                if base_ty.kind == "map":
                    item = base_ty.items[0]
                elif base_ty.kind == "tuple" and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
                    position = node.slice.value
                    item = base_ty.items[position] if -len(base_ty.items) <= position < len(base_ty.items) else None
                elif isinstance(node.slice, ast.Slice):
                    item = base_ty
                else:
                    item = element_of(base_ty)
            return item, base_taint | index_taint
        if isinstance(node, ast.Tuple):
            parts = [self.ev(element) for element in node.elts]
            union: Taint = EMPTY
            for _, part_taint in parts:
                union |= part_taint
            self.parts[id(node)] = tuple(part_taint for _, part_taint in parts)
            return _tuple([part_ty for part_ty, _ in parts]), union
        if isinstance(node, ast.List | ast.Set):
            element_ty: Ty | None = None
            taint = EMPTY
            for element in node.elts:
                part_ty, part_taint = self.ev(element)
                element_ty = merge_ty(element_ty, part_ty)
                taint |= part_taint
            return _seq(element_ty), taint
        if isinstance(node, ast.Dict):
            value_ty: Ty | None = None
            taint = EMPTY
            for key, value in zip(node.keys, node.values):
                taint |= self.ev(key)[1]
                part_ty, part_taint = self.ev(value)
                value_ty = merge_ty(value_ty, part_ty)
                taint |= part_taint
            return _map(value_ty), taint
        if isinstance(node, ast.ListComp | ast.SetComp | ast.GeneratorExp):
            taint = self.generators(node.generators)
            element_ty, element_taint = self.ev(node.elt)
            return _seq(element_ty), taint | element_taint
        if isinstance(node, ast.DictComp):
            taint = self.generators(node.generators)
            value_ty, value_taint = self.ev(node.value)
            return _map(value_ty), taint | self.ev(node.key)[1] | value_taint
        if isinstance(node, ast.Lambda):
            self.bind_parameters(node.args, False, False)
            return None, self.ev(node.body)[1]
        if isinstance(node, ast.Starred | ast.Await):
            return self.ev(node.value)
        if isinstance(node, ast.NamedExpr):
            ty, taint = self.ev(node.value)
            self.bind(node.target, ty, taint)
            return ty, taint
        if isinstance(node, ast.Yield | ast.YieldFrom):
            _, taint = self.ev(node.value)
            if not self.return_targets:
                self.returned.update(taint)
            return None, EMPTY
        if isinstance(node, ast.Slice):
            return None, self.union([node.lower, node.upper, node.step])
        return None, self.union([child for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr)])

    def union(self, nodes: Iterable[ast.expr | None]) -> Taint:
        taint: Taint = EMPTY
        for node in nodes:
            taint |= self.ev(node)[1]
        return taint

    def generators(self, generators: Sequence[ast.comprehension]) -> Taint:
        taint: Taint = EMPTY
        for generator in generators:
            ty, iterated = self.ev(generator.iter)
            self.bind(generator.target, element_of(ty), iterated)
            taint |= iterated
            for condition in generator.ifs:
                self.sink(self.ev(condition)[1], "control", "comprehension filter", condition)
        return taint

    def compare(self, node: ast.Compare) -> Taint:
        operands = [node.left, *node.comparators]
        taint = self.union(operands)
        none_test = all(isinstance(operator, ast.Is | ast.IsNot) for operator in node.ops) and any(
            isinstance(operand, ast.Constant) and operand.value is None for operand in operands
        )
        if none_test:
            # Whether a formatted message exists says nothing about the value formatted into it.
            return frozenset(label for label in taint if not is_text(label))
        return taint

    def attribute(self, node: ast.Attribute) -> tuple[Ty | None, Taint]:
        receiver, taint = self.ev(node.value)
        if receiver is None or receiver.kind != "cls":
            if receiver is None and isinstance(node.ctx, ast.Load):
                self.out.untyped_reads.setdefault(node.attr, set()).add((self.function.path, node.lineno))
            return None, taint
        # A typed receiver is followed through its fields, so the read carries the field alone.
        ty: Ty | None = None
        out: set[Label] = set()
        for cid in sorted(receiver.classes):
            found = self.program.find_field(cid, node.attr)
            if found is not None:
                owner, field = found
                out |= source("field", owner, field.name)
                ty = merge_ty(ty, self.program.field_ty(owner, field))
                self.out.typed_reads.setdefault((owner, field.name), set()).add((self.function.path, node.lineno))
                continue
            method = self.program.find_method(cid, node.attr)
            if method is not None and method.is_property:
                result_ty, result = self.invoke(method, taint, node, [], [])
                ty = merge_ty(ty, result_ty)
                out |= result
        return ty, frozenset(out)

    # ----- calls

    def call(self, node: ast.Call) -> tuple[Ty | None, Taint]:
        func = node.func
        if isinstance(func, ast.Name):
            return self.call_name(node, func.id)
        if isinstance(func, ast.Attribute):
            return self.call_method(node, func)
        _, callee_taint = self.ev(func)
        taint = callee_taint | self.argument_taint(node)
        self.sink(taint, "opaque", "computed callee", node)
        return None, taint

    def arguments(self, node: ast.Call) -> tuple[list[tuple[Ty | None, Taint]], list[tuple[str | None, Ty | None, Taint]]]:
        positional = [self.ev(argument) for argument in node.args]
        keywords = [(keyword.arg, *self.ev(keyword.value)) for keyword in node.keywords]
        return positional, keywords

    def argument_taint(self, node: ast.Call) -> Taint:
        positional, keywords = self.arguments(node)
        taint: Taint = EMPTY
        for _, part in positional:
            taint |= part
        for _, _, part in keywords:
            taint |= part
        return taint

    def declared_sink(self, key: str, node: ast.Call) -> tuple[Ty | None, Taint] | None:
        kind = self.registry.sinks.get(key)
        if kind is None:
            return None
        positional, keywords = self.arguments(node)
        parts = [*positional, *((ty, taint) for _, ty, taint in keywords)]
        for ty, taint in parts:
            self.sink(taint, kind, f"declared sink {key}", node)
            for cid in sorted(classes_in(ty)):
                self.whole_object(cid, kind, key, node, set())
        return None, EMPTY

    def whole_object(self, cid: str, kind: str, key: str, node: ast.AST, seen: set[str]) -> None:
        """A declared sink reads a typed object by reflection: every field, then the fields' classes."""
        if cid in seen:
            return
        seen.add(cid)
        for owner, field in self.program.constructor_fields(cid):
            if kind == "identity" and not field.identity:
                continue
            self.sink([("field", owner, field.name)], kind, f"declared sink {key} (whole {cid})", node)
            for inner in sorted(classes_in(self.program.field_ty(owner, field))):
                self.whole_object(inner, kind, key, node, seen)

    def call_name(self, node: ast.Call, name: str) -> tuple[Ty | None, Taint]:
        if name in self.nested:
            return None, self.argument_taint(node) | frozenset(self.taint.get(name, ()))
        found = self.program.resolve(self.module, name, 0) if name not in self.env else None
        if found is not None and found[0] == "class":
            return self.construct(str(found[1]), node)
        if found is not None and found[0] == "function":
            function = found[1]
            assert isinstance(function, FunctionInfo)
            declared = self.declared_sink(function.key, node)
            if declared is not None:
                return declared
            positional, keywords = self.arguments(node)
            return self.invoke(function, None, node, positional, keywords)
        positional, keywords = self.arguments(node)
        taint: Taint = EMPTY
        for _, part in positional:
            taint |= part
        for _, _, part in keywords:
            taint |= part
        first_ty = positional[0][0] if positional else None
        if _is_builtin_exception(name):
            self.sink(taint, "message", f"{name}(...)", node)
            return None, EMPTY
        if name in _ORDERING_CALLS or name in _COPY_SEQUENCE_CALLS:
            self.ordering_key(node, element_of(first_ty))
        if name in _COPY_SEQUENCE_CALLS:
            return (first_ty if first_ty is not None and first_ty.kind == "seq" else _seq(element_of(first_ty))), taint
        if name == "enumerate":
            return _seq(_tuple([None, element_of(first_ty)])), taint
        if name == "zip":
            return _seq(_tuple([element_of(ty) for ty, _ in positional])), taint
        if name in {"next", "min", "max"}:
            return element_of(first_ty), taint
        if name == "cast" and node.args:
            return self.program.annotation_ty(node.args[0], self.module, 0), taint
        if name == "replace" and positional:
            return self.copy_with(first_ty, keywords, node), EMPTY
        if name in _TEXT_CALLS:
            return None, as_text(taint)
        if name == "print":
            self.sink(taint, "log", "print", node)
            return None, EMPTY
        if name in _REFLECTION_CALLS:
            for cid in sorted(classes_in(first_ty)):
                self.out.escapes.setdefault(cid, set()).add((self.function.path, node.lineno, f"{name}()"))
            return None, taint
        if name in _PASS_THROUGH_CALLS:
            return None, taint
        if name in self.env or name in self.taint:
            # A callable held in a local: the result may depend on anything passed to it.
            self.sink(taint, "opaque", f"local callable {name}()", node)
            return None, taint | frozenset(self.taint.get(name, ()))
        self.sink(taint, "opaque", f"{name}()", node)
        self.note_escapes(node, positional, keywords, f"{name}()")
        return None, taint

    def ordering_key(self, node: ast.Call, element: Ty | None) -> None:
        for keyword in node.keywords:
            if keyword.arg == "key" and isinstance(keyword.value, ast.Lambda):
                arguments = keyword.value.args.args
                if arguments:
                    self.env[arguments[0].arg] = merge_ty(self.env.get(arguments[0].arg), element)
                self.sink(self.ev(keyword.value.body)[1], "order", "sort key", keyword.value)

    def copy_with(self, ty: Ty | None, keywords: Sequence[tuple[str | None, Ty | None, Taint]], node: ast.AST) -> Ty | None:
        for cid in sorted(classes_in(ty)):
            for name, _, taint in keywords:
                found = None if name is None else self.program.find_field(cid, name)
                if found is not None:
                    self.flow(taint, "product", f"{found[0]}.{found[1].name}", node)
        return ty

    def note_escapes(
        self,
        node: ast.Call,
        positional: Sequence[tuple[Ty | None, Taint]],
        keywords: Sequence[tuple[str | None, Ty | None, Taint]],
        callee: str,
    ) -> None:
        for ty in [*(ty for ty, _ in positional), *(ty for _, ty, _ in keywords)]:
            for cid in sorted(classes_in(ty)):
                self.out.escapes.setdefault(cid, set()).add((self.function.path, node.lineno, callee))

    def construct(self, cid: str, node: ast.Call) -> tuple[Ty | None, Taint]:
        declared = self.declared_sink(cid, node)
        if declared is not None:
            return _cls(cid), EMPTY
        positional, keywords = self.arguments(node)
        initializer = self.program.find_method(cid, "__init__")
        if self.program.is_exception(cid) and initializer is None:
            for _, taint in positional:
                self.sink(taint, "message", f"{cid}(...)", node)
            for _, _, taint in keywords:
                self.sink(taint, "message", f"{cid}(...)", node)
            return _cls(cid), EMPTY
        if initializer is not None:
            self.invoke(initializer, EMPTY, node, positional, keywords)
            return _cls(cid), EMPTY
        fields = self.program.constructor_fields(cid)
        for index, (_, taint) in enumerate(positional):
            if index < len(fields):
                owner, field = fields[index]
                self.flow(taint, "product", f"{owner}.{field.name}", node)
        for name, _, taint in keywords:
            found = None if name is None else self.program.find_field(cid, name)
            if found is not None:
                self.flow(taint, "product", f"{found[0]}.{found[1].name}", node)
            elif taint:
                self.sink(taint, "opaque", f"{cid}(**unmapped)", node)
        return _cls(cid), EMPTY

    def call_method(self, node: ast.Call, func: ast.Attribute) -> tuple[Ty | None, Taint]:
        method = func.attr
        if isinstance(func.value, ast.Name) and func.value.id not in self.env:
            found = self.program.resolve(self.module, func.value.id, 0)
            if found is not None and found[0] == "class":
                cid = str(found[1])
                if method in _VALIDATING_CONSTRUCTORS:
                    return _cls(cid), self.argument_taint(node)
                target = self.program.find_method(cid, method)
                if target is not None:
                    declared = self.declared_sink(target.key, node)
                    if declared is not None:
                        return declared
                    positional, keywords = self.arguments(node)
                    return self.invoke(target, EMPTY if target.binds_first else None, node, positional, keywords)
            if func.value.id in _LOG_RECEIVERS and method in _LOG_METHODS:
                self.sink(self.argument_taint(node), "log", f"{func.value.id}.{method}()", node)
                return None, EMPTY
        if isinstance(func.value, ast.Call) and _call_name(func.value.func) == "super" and self.function.owner is not None:
            positional, keywords = self.arguments(node)
            for base in self.program.lineage(self.function.owner)[1:]:
                inherited = self.program.classes[base].methods.get(method)
                if inherited is not None:
                    return self.invoke(inherited, EMPTY, node, positional, keywords)
            if self.program.is_exception(self.function.owner):
                # ``super().__init__(message)`` of an exception stores the text it is raised with.
                for _, part in positional:
                    self.sink(part, "message", "exception message", node)
                for _, _, part in keywords:
                    self.sink(part, "message", "exception message", node)
                return None, EMPTY
        receiver_ty, receiver_taint = self.ev(func.value)
        positional, keywords = self.arguments(node)
        taint: Taint = EMPTY
        for _, part in positional:
            taint |= part
        for _, _, part in keywords:
            taint |= part
        if receiver_ty is not None and receiver_ty.kind == "cls":
            targets = [self.program.find_method(cid, method) for cid in sorted(receiver_ty.classes)]
            resolved = [target for target in targets if target is not None]
            if resolved:
                ty: Ty | None = None
                result: Taint = EMPTY
                for target in resolved:
                    declared = self.declared_sink(target.key, node)
                    if declared is not None:
                        continue
                    target_ty, target_result = self.invoke(
                        target, receiver_taint if target.binds_first else None, node, positional, keywords
                    )
                    ty = merge_ty(ty, target_ty)
                    result |= target_result
                return ty, result
            if method in _REFLECTION_METHODS:
                for cid in sorted(receiver_ty.classes):
                    self.out.escapes.setdefault(cid, set()).add((self.function.path, node.lineno, f".{method}()"))
                return None, receiver_taint | taint
            if method == "model_copy":
                for name, value_ty, value_taint in keywords:
                    if name == "update":
                        self.sink(value_taint, "opaque", "model_copy(update=...)", node)
                return receiver_ty, receiver_taint
        if method in _MUTATORS:
            root = _root_name(func.value)
            if root is not None:
                self.taint.setdefault(root, set()).update(taint)
                if method in {"append", "add", "appendleft"} and positional and isinstance(func.value, ast.Name):
                    self.env[root] = merge_ty(self.env.get(root), _seq(positional[0][0]))
            return None, EMPTY
        if receiver_ty is not None and receiver_ty.kind == "map":
            if method == "items":
                return _seq(_tuple([None, receiver_ty.items[0]])), receiver_taint
            if method == "values":
                return _seq(receiver_ty.items[0]), receiver_taint
            if method in {"get", "pop"}:
                return receiver_ty.items[0], receiver_taint | taint
        if method in {"join", "format"}:
            return None, as_text(receiver_taint | taint)
        if method == "sort":
            self.ordering_key(node, element_of(receiver_ty))
            return None, EMPTY
        if receiver_taint:
            # A method of a followed value (``label.strip()``, ``entries.items()``) yields a value derived from it.
            return None, receiver_taint | taint
        self.sink(taint, "opaque", f".{method}()", node)
        self.note_escapes(node, positional, keywords, f".{method}()")
        return None, taint

    def invoke(
        self,
        function: FunctionInfo,
        receiver_taint: Taint | None,
        node: ast.AST,
        positional: Sequence[tuple[Ty | None, Taint]],
        keywords: Sequence[tuple[str | None, Ty | None, Taint]],
    ) -> tuple[Ty | None, Taint]:
        self.out.call_sites[function.key] = self.out.call_sites.get(function.key, 0) + 1
        assert isinstance(function.node, ast.FunctionDef | ast.AsyncFunctionDef)
        signature = function.node.args
        ordered = [argument.arg for argument in signature.posonlyargs + signature.args]
        named = set(ordered) | {argument.arg for argument in signature.kwonlyargs}
        module = self.program.modules[function.path]
        annotations = {argument.arg: argument.annotation for argument in [*signature.posonlyargs, *signature.args, *signature.kwonlyargs]}
        passed: dict[str, Taint] = {}
        if receiver_taint is not None and ordered:
            passed[ordered[0]] = receiver_taint
            ordered = ordered[1:]
        for index, (ty, taint) in enumerate(positional):
            if index < len(ordered):
                parameter = ordered[index]
            elif signature.vararg is not None:
                parameter = signature.vararg.arg
            else:
                continue
            passed[parameter] = passed.get(parameter, EMPTY) | taint
            self.note_untyped_parameter(ty, annotations.get(parameter), module, function, node)
        for name, ty, taint in keywords:
            if name is not None and name in named:
                parameter = name
            elif signature.kwarg is not None:
                parameter = signature.kwarg.arg
            else:
                continue
            passed[parameter] = passed.get(parameter, EMPTY) | taint
            self.note_untyped_parameter(ty, annotations.get(parameter), module, function, node)
        for parameter, taint in passed.items():
            self.flow(taint, "call", f"{function.key}::{parameter}", node)
        positions = self.summaries.positions.get(function.key)
        if positions is not None:
            self.parts[id(node)] = tuple(_returned_to_caller(position, function.key, passed) for position in positions)
        return self.program.return_ty(function), _returned_to_caller(self.summaries.flat.get(function.key, EMPTY), function.key, passed)

    def note_untyped_parameter(
        self, ty: Ty | None, annotation: ast.expr | None, module: ModuleInfo, function: FunctionInfo, node: ast.AST
    ) -> None:
        """A typed object bound to a parameter with no class annotation is read, if at all, out of sight."""
        passed = classes_in(ty)
        if not passed:
            return
        declared = classes_in(self.program.annotation_ty(annotation, module, 0))
        for cid in sorted(passed):
            if not (set(self.program.lineage(cid)) & declared):
                self.out.escapes.setdefault(cid, set()).add((self.function.path, getattr(node, "lineno", 0), f"{function.name}()"))


def _returned_to_caller(returned: Taint, key: str, passed: Mapping[str, Taint]) -> Taint:
    """A callee's return in the caller's terms.

    The callee's parameter stands for what this call passed: values for the value
    variant, formatted text for the text variant.
    """
    result: set[Label] = set()
    for label in returned:
        if label[0] in {"param", "tparam"} and label[1] == key:
            wanted = label[0] == "tparam"
            result |= {item for item in passed.get(label[2], EMPTY) if is_text(item) == wanted}
        else:
            result.add(label)
    return frozenset(result)


def merge_positions(returns: Sequence[tuple[Taint, ...] | None]) -> tuple[Taint, ...] | None:
    """Per-position returns when every return is a tuple of one length, else None."""
    if not returns or any(parts is None for parts in returns):
        return None
    known = [parts for parts in returns if parts is not None]
    if len({len(parts) for parts in known}) != 1:
        return None
    return tuple(frozenset().union(*column) for column in zip(*known))


def _root_name(node: ast.expr) -> str | None:
    while isinstance(node, ast.Subscript | ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


@dataclass
class Analysis:
    program: Program
    findings: Findings
    rounds: int
    converged: bool


def analyse(scan_root: pathlib.Path, registry: Registry) -> Analysis:
    """Run every function to a fixed point of its return summary and inferred attribute types."""
    program = Program(scan_root)
    unknown = sorted(key for key in registry.sinks if key not in program.functions and key not in program.classes)
    unknown.extend(sorted(key for key in registry.accessors if key not in program.classes))
    program.index_accessors(registry.accessors)
    if unknown:
        raise ValueError(f"Registry names no function or class under {scan_root}: {', '.join(unknown)}")
    undeclarable = sorted(kind for kind in set(registry.sinks.values()) if kind not in DECLARABLE_KINDS)
    if undeclarable:
        raise ValueError(f"Registry sink kind must be one of {sorted(DECLARABLE_KINDS)}: {', '.join(undeclarable)}")
    summaries = Summaries({}, {})
    findings = Findings.empty()
    for round_number in range(1, MAX_ROUNDS + 1):
        findings = Findings.empty()
        before_types = dict(program.attr_types)
        # Overloads and conditional definitions share a key: their returns are one summary.
        flat: dict[str, Taint] = {}
        by_position: dict[str, list[tuple[Taint, ...] | None]] = {}
        for function in program.units:
            returned, positions = _Unit(program, registry, function, summaries, findings).run()
            flat[function.key] = flat.get(function.key, EMPTY) | returned
            by_position.setdefault(function.key, []).append(positions)
        merged = {key: merge_positions(parts) for key, parts in by_position.items()}
        following = Summaries(flat, {key: parts for key, parts in merged.items() if parts is not None})
        changed = following != summaries
        summaries = following
        if not changed and before_types == program.attr_types:
            return Analysis(program, findings, round_number, True)
    return Analysis(program, findings, MAX_ROUNDS, False)


# --------------------------------------------------------------------------- report


@dataclass(frozen=True)
class Family:
    """One declaration family: where to scan, which classes declare it, and its registry."""

    name: str
    scan_root: str
    declaration_classes: tuple[str, ...]
    registry: Registry


@dataclass(frozen=True)
class Evidence:
    kind: str
    detail: str
    path: str
    line: int
    chain: tuple[str, ...]


@dataclass
class FieldReport:
    owner: str
    name: str
    path: str
    line: int
    identity_marker: bool
    classification: str
    basis: str
    evidence: list[Evidence]
    copied_into: list[str]
    reached_onward: list[str]
    untyped_same_name_reads: list[tuple[str, int]]
    string_mentions: list[tuple[str, int]]
    unresolved_returns: list[str]


@dataclass
class FamilyReport:
    family: str
    scan_root: str
    files: int
    rounds: int
    converged: bool
    fields: list[FieldReport]
    optional_fields: list[str]
    escapes: dict[str, list[tuple[str, int, str]]]


def _describe(label: Label) -> str:
    if label[0] == "field":
        return f"{label[1]}.{label[2]}"
    return f"{label[1].rsplit('::', 1)[-1]}({label[2]})"


def collect_evidence(analysis: Analysis, start: Label) -> tuple[list[Evidence], list[str], list[str], list[str]]:
    """Follow one field through product hops and callee parameters to its terminal uses.

    Returns the evidence, the fields the value is copied into directly, the fields it
    reaches through those, and the functions that return it without a resolved caller.
    """
    evidence: dict[tuple[str, str, int, str], Evidence] = {}
    reached: list[str] = []
    direct = 0
    unresolved: list[str] = []
    # A value may be formatted at any point, so following a value follows its text variant too.
    seen = {start, *as_text([start])}
    pending: list[tuple[Label, tuple[str, ...]]] = [(label, ()) for label in sorted(seen)]
    while pending:
        label, chain = pending.pop(0)
        for kind, detail, path, line in sorted(analysis.findings.sinks.get(label, ())):
            if kind in {"product", "tproduct"}:
                owner, name = detail.rsplit(".", 1)
                following: Label = ("field" if kind == "product" else "tfield", owner, name)
                hop = f"{detail} ({path}:{line})"
            elif kind in {"call", "tcall"}:
                key, parameter = detail.rsplit("::", 1)
                following = ("param" if kind == "call" else "tparam", key, parameter)
                hop = ""
            elif kind == "return":
                if analysis.findings.call_sites.get(detail, 0) == 0 and label[0] == "field" and detail not in unresolved:
                    unresolved.append(detail)
                continue
            else:
                key_tuple = (kind, path, line, detail)
                if key_tuple not in evidence:
                    evidence[key_tuple] = Evidence(kind, detail, path, line, chain)
                continue
            if following[0] in {"field", "tfield"} and detail not in reached:
                # The search is breadth first, so the fields copied into directly come first.
                reached.append(detail)
                direct += not chain
            for item in sorted({following, *as_text([following])}):
                if item not in seen:
                    seen.add(item)
                    pending.append((item, (*chain, hop) if hop else chain))
    # Within a kind the direct uses come first: they are the ones a reader can check fastest.
    ordered = sorted(evidence.values(), key=lambda item: (item.kind, len(item.chain), item.path, item.line, item.detail))
    return ordered, reached[:direct], reached[direct:], sorted(unresolved)


def classify(evidence: Sequence[Evidence], validator_paths: Mapping[str, Sequence[tuple[int, int]]]) -> tuple[str, str]:
    """The class of a field and the basis for it.

    ``validator_paths`` gives the line ranges of the declaration classes' own bodies: a field
    whose only behavioural evidence sits there is refused or accepted but never executed.
    """
    behavioural = [item for item in evidence if item.kind in BEHAVIOURAL_KINDS]
    if behavioural:
        outside = [
            item for item in behavioural if not any(first <= item.line <= last for first, last in validator_paths.get(item.path, ()))
        ]
        if not outside:
            return BEHAVIOURAL, "declaration validators only"
        if all(item.kind == "opaque" for item in outside):
            return BEHAVIOURAL, "assumed: reaches only calls outside the scan root"
        return BEHAVIOURAL, "branch test or sort key"
    kinds = sorted({item.kind for item in evidence})
    if kinds:
        return METADATA_ONLY, ", ".join(kinds)
    return NONE, "no read reaches a use"


_STRENGTH = {NONE: 0, METADATA_ONLY: 1, BEHAVIOURAL: 2}


def with_members(
    field: tuple[str, str],
    own: Mapping[tuple[str, str], tuple[str, str]],
    members: Mapping[tuple[str, str], Sequence[str]],
    seen: frozenset[str],
) -> tuple[str, str]:
    """A field that holds declarations of the family is consumed at least as strongly as their fields.

    Iterating ``rules`` to reach each rule's fields leaves no use of ``rules`` itself, so the
    container takes the strongest class among the fields of the classes it holds.
    """
    classification, basis = own[field]
    for member in members[field]:
        if member in seen:
            continue
        for other in sorted(key for key in own if key[0] == member):
            inner, _ = with_members(other, own, members, seen | {member})
            if _STRENGTH[inner] > _STRENGTH[classification]:
                classification, basis = inner, f"holds {member}, whose field {other[1]} is {inner}"
    return classification, basis


def _string_mentions(program: Program, names: frozenset[str]) -> dict[str, list[tuple[str, int]]]:
    mentions: dict[str, list[tuple[str, int]]] = {name: [] for name in names}
    for module in program.modules.values():
        for node in ast.walk(module.tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in names:
                mentions[node.value].append((module.path, node.lineno))
    return mentions


def build_report(family: Family, repository_root: pathlib.Path) -> FamilyReport:
    analysis = analyse(repository_root / family.scan_root, family.registry)
    program = analysis.program
    missing = [name for name in family.declaration_classes if name not in program.classes]
    if missing:
        raise ValueError(f"Family {family.name!r} names classes not found under {family.scan_root}: {', '.join(missing)}")
    validator_paths: dict[str, list[tuple[int, int]]] = {}
    for cid in family.declaration_classes:
        info = program.classes[cid]
        validator_paths.setdefault(info.path, []).append((info.node.lineno, info.node.end_lineno or info.node.lineno))
    required: list[tuple[str, FieldInfo]] = []
    optional: list[str] = []
    traced: dict[tuple[str, str], tuple[list[Evidence], list[str], list[str], list[str]]] = {}
    own: dict[tuple[str, str], tuple[str, str]] = {}
    for cid in family.declaration_classes:
        for field in program.classes[cid].fields.values():
            if not field.declared:
                continue
            if field.required:
                required.append((cid, field))
            else:
                optional.append(f"{cid}.{field.name}")
            traced[cid, field.name] = collect_evidence(analysis, ("field", cid, field.name))
            own[cid, field.name] = classify(traced[cid, field.name][0], validator_paths)
    members = {
        (cid, field.name): sorted(classes_in(program.field_ty(cid, field)) & set(family.declaration_classes))
        for cid in family.declaration_classes
        for field in program.classes[cid].fields.values()
        if field.declared
    }
    mentions = _string_mentions(program, frozenset(field.name for _, field in required))
    fields: list[FieldReport] = []
    touched = set(family.declaration_classes)
    for cid, field in required:
        evidence, direct, onward, unresolved = traced[cid, field.name]
        touched.update(item.rsplit(".", 1)[0] for item in direct)
        classification, basis = with_members((cid, field.name), own, members, frozenset())
        fields.append(
            FieldReport(
                cid,
                field.name,
                program.classes[cid].path,
                field.lineno,
                field.identity,
                classification,
                basis,
                evidence,
                direct,
                onward,
                sorted(analysis.findings.untyped_reads.get(field.name, ())),
                sorted(mentions[field.name]),
                unresolved,
            )
        )
    escapes = {cid: sorted(analysis.findings.escapes[cid]) for cid in sorted(touched) if cid in analysis.findings.escapes}
    return FamilyReport(family.name, family.scan_root, len(program.modules), analysis.rounds, analysis.converged, fields, optional, escapes)


def _count_kinds(evidence: Sequence[Evidence]) -> str:
    counts: dict[str, int] = {}
    for item in evidence:
        counts[item.kind] = counts.get(item.kind, 0) + 1
    return ", ".join(f"{kind} {count}" for kind, count in sorted(counts.items())) or "-"


def render_text(report: FamilyReport, sites: int) -> str:
    lines = [
        f"Required-field consumer report: family `{report.family}` (prototype, not a gate)",
        f"Scan root: {report.scan_root} ({report.files} files). Fixed point: {report.rounds} round(s), "
        f"{'converged' if report.converged else 'NOT CONVERGED: do not trust this output'}.",
        "",
        "| Class | Field | Class of consumption | Basis | Evidence | Reaches hash sink | Untyped same-name reads | String mentions |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for field in report.fields:
        hashed = "yes" if any(item.kind == "identity" for item in field.evidence) else "no"
        if not field.identity_marker:
            hashed += " (marked identity: False)"
        lines.append(
            f"| {field.owner} | {field.name} | {field.classification} | {field.basis} | {_count_kinds(field.evidence)} | {hashed} | "
            f"{len(field.untyped_same_name_reads)} | {len(field.string_mentions)} |"
        )
    lines.append("")
    lines.append(f"Fields with a default, not analysed: {', '.join(report.optional_fields) or 'none'}.")
    for field in report.fields:
        lines.append("")
        lines.append(f"## {field.owner}.{field.name} ({field.path}:{field.line}): {field.classification}")
        lines.append(f"Basis: {field.basis}.")
        if field.copied_into:
            lines.append(f"Copied into: {', '.join(field.copied_into)}. Reaches {len(field.reached_onward)} further field(s) from there.")
        for kind in sorted({item.kind for item in field.evidence}):
            matching = [item for item in field.evidence if item.kind == kind]
            lines.append(f"- {kind}: {len(matching)} site(s)")
            # A finding is checked by hand against every site, so it lists them all.
            shown = matching if field.classification != BEHAVIOURAL else matching[:sites]
            for item in shown:
                via = f" via {' -> '.join(item.chain)}" if item.chain else ""
                lines.append(f"  - {item.path}:{item.line} {item.detail}{via}")
            if len(matching) > len(shown):
                lines.append(f"  - ... {len(matching) - len(shown)} more")
        if field.unresolved_returns:
            lines.append(f"- open: returned by a function with no resolved caller: {', '.join(field.unresolved_returns)}")
    lines.append("")
    lines.append("## Whole objects handed to code the tracer cannot follow")
    if not report.escapes:
        lines.append("None recorded.")
    for cid, sites_for_class in report.escapes.items():
        lines.append(f"- {cid}: {len(sites_for_class)} site(s)")
        for path, line, callee in sites_for_class[:sites]:
            lines.append(f"  - {path}:{line} {callee}")
        if len(sites_for_class) > sites:
            lines.append(f"  - ... {len(sites_for_class) - sites} more")
    return "\n".join(lines) + "\n"


def render_json(report: FamilyReport) -> str:
    payload = {
        "family": report.family,
        "scan_root": report.scan_root,
        "files": report.files,
        "rounds": report.rounds,
        "converged": report.converged,
        "optional_fields": report.optional_fields,
        "fields": [
            {
                "class": field.owner,
                "field": field.name,
                "declared_at": f"{field.path}:{field.line}",
                "identity_marker": field.identity_marker,
                "classification": field.classification,
                "basis": field.basis,
                "copied_into": field.copied_into,
                "reached_onward": field.reached_onward,
                "evidence": [
                    {"kind": item.kind, "site": f"{item.path}:{item.line}", "detail": item.detail, "via": list(item.chain)}
                    for item in field.evidence
                ],
                "untyped_same_name_reads": [f"{path}:{line}" for path, line in field.untyped_same_name_reads],
                "string_mentions": [f"{path}:{line}" for path, line in field.string_mentions],
                "unresolved_returns": field.unresolved_returns,
            }
            for field in report.fields
        ],
        "escapes": {cid: [f"{path}:{line} {callee}" for path, line, callee in sites] for cid, sites in report.escapes.items()},
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


# --------------------------------------------------------------------------- families

#: ``townlet.identity`` freezes a value by walking ``model_fields`` and ``dataclasses.fields``.
#: The tracer cannot follow reflection, so these three functions are declared hash sinks.
_TOWNLET_IDENTITY_SINKS = {
    "identity.py::identity": "identity",
    "identity.py::resolve_value": "identity",
    "identity.py::resolve_values": "identity",
}

#: ``CompilationMessage`` is the compiler's diagnostic record (code, text, location). Its text is
#: deduplicated and tested for presence while a ``CompilationError`` is assembled, which the tracer
#: would otherwise read as a branch on the value.
_TOWNLET_DIAGNOSTIC_SINKS = {"CompilationMessage": "message"}

#: The parsed pack and its levels expose each family through these descriptors
#: (``rules = OptionalConfig("rules", RulesConfig)``), whose ``__get__`` is generic.
_TOWNLET_ACCESSORS = {"RequiredConfig": 1, "OptionalConfig": 1}

FAMILIES: dict[str, Family] = {
    "rules": Family(
        name="rules",
        scan_root="src/townlet",
        declaration_classes=("RulesConfig", "TransitionRuleConfig", "TransitionRuleWriteConfig"),
        registry=Registry(sinks={**_TOWNLET_IDENTITY_SINKS, **_TOWNLET_DIAGNOSTIC_SINKS}, accessors=_TOWNLET_ACCESSORS),
    ),
}


def iter_families() -> Iterator[str]:
    yield from sorted(FAMILIES)


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Report how each required field of a declaration family is consumed (prototype).")
    parser.add_argument("--family", required=True, choices=list(iter_families()), help="Declaration family to report on")
    parser.add_argument("--format", required=True, choices=["text", "json"], help="Output format")
    parser.add_argument("--sites", required=True, type=int, help="Evidence sites to list per kind in the text format")
    arguments = parser.parse_args(argv[1:])
    repository_root = pathlib.Path(__file__).resolve().parent.parent
    report = build_report(FAMILIES[arguments.family], repository_root)
    sys.stdout.write(render_json(report) if arguments.format == "json" else render_text(report, arguments.sites))
    if not report.converged:
        print(f"The analysis did not reach a fixed point in {MAX_ROUNDS} rounds.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
