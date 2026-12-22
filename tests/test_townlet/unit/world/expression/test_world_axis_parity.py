"""Expression world axes are independent of batch, row and element extents."""

import operator
from dataclasses import replace
from itertools import product

import pytest
import torch

from tests.test_townlet.helpers.expression import expression_context
from tests.test_townlet.helpers.meter_registry import meter_registry
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.vfs.namespace import Symbol, SymbolKind
from townlet.vfs.random_draws import DrawInstant
from townlet.vfs.schema import VariableScope
from townlet.world.affordance_layout import AffordanceLayout
from townlet.world.expression.ast_nodes import BinaryOp, Constant, FunctionCall, IfThenElse, OperatorType, UnaryOp, Variable, read_paths
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.domain import ExpressionDomainError, KernelResult, Typed
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import (
    FUNCTION_SPECS,
    REQUIRES_COLLECTIONS,
    REQUIRES_DAY_LENGTH,
    REQUIRES_HISTORY,
    REQUIRES_POSITIONS,
    REQUIRES_RANDOM,
    SHAPE_AGENT_ROWS,
    FunctionFacts,
    VectorTypes,
)
from townlet.world.expression.history import TemporalHistory
from townlet.world.expression.parser import ExpressionParser
from townlet.world.expression.type_checker import TypeChecker, TypeCheckError

CPU = torch.device("cpu")
KINDS = ("int", "float", "bool", "str", "vec2f", "vecNf", "vecNi", "tensor1d", "tensor2d", "effect_ref")
SCHEMA = {f"{prefix}_{kind}": kind for kind in KINDS if kind != "str" for prefix in ("live", "fixed")}
WORLD_PAYLOADS = {f"world_{kind}": kind for kind in KINDS if kind in VectorTypes | {"tensor1d"}}
SCHEMA.update(WORLD_PAYLOADS)
SCHEMA.update(g="float", a="float", positive_int="int", positive_float="float")
PARSER = ExpressionParser()
# Positions here are small non-negative coordinates: a clamp grid measures them as plain manhattan.
SUBSTRATE = Grid2DSubstrate(64, 64, ("clamp", "clamp"), "manhattan", "square", False, blocked=())


def evaluators(n, rows, width):
    lead = (n, *rows)
    lanes = torch.arange(torch.tensor(lead).prod()).reshape(lead)
    values = {
        "int": lanes.remainder(2),
        "float": torch.where(lanes % 3 == 0, -0.0, lanes.float() / 7 - 0.5),
        "bool": lanes % 2 == 0,
        "effect_ref": lanes.remainder(3) - 1,
        "vec2f": lanes[..., None].float() / 8 - torch.arange(2),
        "vecNf": lanes[..., None].float() / 8 - torch.arange(width),
        "vecNi": (lanes[..., None] + torch.arange(width)).remainder(width),
        "tensor1d": lanes[..., None].float() / 3 - torch.arange(width),
        "tensor2d": lanes[..., None, None].float() / 3 + torch.arange(3)[:, None] - torch.arange(width),
    }
    # Fixed vectors/tensors are invariants with nontrivial element patterns.
    fixed = {f"fixed_{kind}": value[(slice(0, 1),) * len(lead)] for kind, value in values.items()}
    live = {f"live_{kind}": value for kind, value in values.items()}
    positions = torch.stack((torch.arange(n).float(), torch.arange(n).float() + 1), -1)
    keys = tuple(11 + i * 31 for i in range(n))

    def run(selection):
        vs = {name: value[selection] for name, value in live.items()}
        history = None
        if not rows:
            past = {name: ~value if value.dtype == torch.bool else value - 1 for name, value in vs.items() if value.ndim == 1}
            past.update({name: value.expand(n)[selection] for name, value in fixed.items() if value.ndim == 1})
            history = TemporalHistory({f"vfs.{name}": 4 for name in past}, CPU)
            history.seed(past)
        world_keys = keys[selection]
        vs.update(
            a=lanes[selection].float(),
            g=torch.arange(n)[selection].float(),
            positive_int=lanes[selection].remainder(3) + 1,
            positive_float=0.25 + lanes[selection].float() / 16,
        )
        worlds = {name: live[f"live_{kind}"][(selection, *(0,) * len(rows))] for name, kind in WORLD_PAYLOADS.items()}
        frame = Frame(len(world_keys), rows)
        reads = {}
        for name, v in (vs | fixed).items():
            scope = VariableScope.AFFORDANCE if rows and name != "g" else VariableScope.GLOBAL
            if rows and name == "g":
                v = frame.place(v, "world", 0)
            rank = v.ndim - frame.lead
            reads[name] = Symbol(SymbolKind.VARIABLE, name, SCHEMA[name], scope, True, rank, False), v
        for name, value in worlds.items():
            rank = value.ndim - 1
            reads[name] = Symbol(SymbolKind.VARIABLE, name, SCHEMA[name], VariableScope.GLOBAL, True, rank, False), frame.place(
                value, "world", rank
            )
        context = ExecutionContext(
            frame,
            reads,
            CPU,
            None if rows else positions[selection],
            None if rows else AffordanceLayout((positions * 2 + 1)[selection, None, :], {"probe": 0}),
            history,
            None,
            DrawInstant(world_keys, CPU).stream("parity", frame.shape),
            substrate=None if rows else SUBSTRATE,
            day_length=7,
            variable_bounds=None,
            interactions=None,
            collection_read=None,
        )
        return Evaluator(frame, context)

    return run(slice(None)), [run(slice(i, i + 1)) for i in range(n)]


BOUNDS = {"live_float": (-4.0, 4.0), "fixed_float": (-4.0, 4.0), "positive_float": (0.0, 2.0)}
"""The float reads that declare bounds, so ``fraction`` has generated cases where a context serves them."""


def function_facts():
    facts = FunctionFacts(
        SUBSTRATE.position_dim,
        frozenset({"probe"}),
        {"parity": frozenset({"probe"})},
        BOUNDS,
        {},
        {"parity": 7},
    )
    symbols = {name: Symbol(SymbolKind.VARIABLE, name, kind, VariableScope.GLOBAL, True, 0, False) for name, kind in SCHEMA.items()}
    return facts, symbols


# Defined only for a positive (`log`) or non-negative (`sqrt`) first argument, which the
# generated in-domain cases read from the positive columns.
POSITIVE_FIRST_ARGUMENT = frozenset({"log", "sqrt"})


def sized_checker(widths):
    """A bare check knows no read's width, and two differently named vectors agree only by width."""
    checker = TypeChecker(SCHEMA)
    checker._read_widths = widths
    return checker


def vector_widths(width):
    return {name: 2 if kind == "vec2f" else width for name, kind in SCHEMA.items() if kind in VectorTypes}


def cases(checker, carries, width):
    facts, symbols = function_facts()
    for spec in FUNCTION_SPECS.values():
        if not set(spec.requires) <= carries:
            continue
        if REQUIRES_COLLECTIONS in spec.requires:
            # Collection and group operands are identifiers in the grammar.
            example = {
                "count": "count(probe, box)",
                "capacity": "capacity(probe)",
                "contains": "contains(probe, item)",
                "occupied": "occupied(probe, 1)",
                "located": "located(item)",
                "placed": "placed(item)",
            }[spec.name]
            node = PARSER.parse(example)
            yield spec.name, node, checker.check(node)
            continue
        produced = 0
        sizes = (2, 8, 40) if spec.max_args is None else range(spec.min_args, spec.max_args + 1)
        if spec.name == "vector":
            sizes = (2, width)  # the arity is the result's width
        for arity in sizes:
            kinds = product(KINDS, repeat=arity) if arity <= 4 else ((kind,) * arity for kind in KINDS)
            for arg_types in kinds:
                try:
                    spec.validate_args(list(arg_types))
                except ValueError:
                    continue
                vectors = [2 if kind == "vec2f" else width for kind in arg_types if kind in VectorTypes | {"tensor2d"}]
                if REQUIRES_POSITIONS in spec.requires:
                    # A position function's vector argument shares the substrate's axes.
                    vectors.append(facts.position_rank)
                if len(set(vectors)) > 1:
                    continue
                # Toggle one argument in either direction. This also covers a dynamic
                # mask with two invariant payloads (the original coincident-axis defect).
                candidates = {(False,) * arity, (True,) * arity}
                for i in range(arity):
                    candidates.add(tuple(j == i for j in range(arity)))
                    candidates.add(tuple(j != i for j in range(arity)))
                for invariant in sorted(candidates):
                    nodes = []
                    for i, (kind, fixed) in enumerate(zip(arg_types, invariant, strict=True)):
                        if kind == "str":
                            node = Constant("probe" if i == 0 else "manhattan")
                        elif kind in ("bool", "int", "float"):
                            positive = i == 0 and spec.name in POSITIVE_FIRST_ARGUMENT
                            if fixed:
                                node = Constant({"bool": bool(i % 2), "int": 0 if i == 0 and not positive else 2, "float": 0.5}[kind])
                                if i == 1 and arg_types[0] in VectorTypes | {"tensor1d"}:
                                    node = Constant(1)
                            elif positive or (i == 1 and kind != "bool" and arg_types[0] not in VectorTypes | {"tensor1d"}):
                                node = Variable("positive_" + kind)
                            else:
                                node = Variable("live_" + kind)
                        else:
                            node = Variable(f"{'fixed' if fixed else 'live'}_{kind}")
                        nodes.append(node)
                    args = tuple(nodes)
                    if any(rule(spec.name, args, facts, symbols) for rule in spec.literal_rules):
                        continue
                    node = FunctionCall(spec.name, args)
                    produced += 1
                    yield spec.name, node, checker.check(node)
        assert produced, f"No valid case for {spec.name}"
    for op in OperatorType:
        for kind, literal in (("int", 2), ("float", 0.5), ("bool", True)):
            read = Variable(f"live_{kind}")
            const = Constant(literal)
            node = UnaryOp(op, read)
            try:
                yield op.name, node, checker.check(node)
            except TypeCheckError:
                pass
            for left, right in ((read, const), (const, read), (read, read)):
                if op in {OperatorType.DIV, OperatorType.MOD}:
                    right = BinaryOp(right, OperatorType.ADD, Constant(3))
                if op is OperatorType.POW and kind == "float" and left is read:
                    # A negative base to a fractional power is NaN, outside the domain.
                    left = Variable("positive_float")
                node = BinaryOp(left, op, right)
                try:
                    yield op.name, node, checker.check(node)
                except TypeCheckError:
                    continue
    for kind in ("vec2f", "vecNf", "vecNi"):
        for prefix in ("live", "fixed", "world"):
            vector = Variable(f"{prefix}_{kind}")
            nodes = [
                UnaryOp(OperatorType.SUB, vector),
                BinaryOp(vector, OperatorType.DIV, Variable("positive_int")),
                BinaryOp(vector, OperatorType.DIV, Constant(0.5)),
            ]
            for number in (Variable("live_int"), Variable("live_float"), Variable("g"), Constant(2), Constant(1.0)):
                nodes += [BinaryOp(vector, OperatorType.MUL, number), BinaryOp(number, OperatorType.MUL, vector)]
            if kind == "vec2f":  # the other widths are unknown to a schema of types alone
                for op in (OperatorType.ADD, OperatorType.SUB):
                    nodes += [BinaryOp(vector, op, Variable("live_vec2f")), BinaryOp(Variable("fixed_vec2f"), op, vector)]
            for node in nodes:
                yield node.op.name, node, checker.check(node)
    for kind in ("int", "float", "bool", "vec2f", "vecNf", "vecNi", "tensor1d", "tensor2d"):
        node = IfThenElse(Variable("live_bool"), Variable(f"live_{kind}"), Variable(f"fixed_{kind}"))
        yield "if", node, checker.check(node)
        if kind in WORLD_PAYLOADS.values():
            node = IfThenElse(Variable("live_bool"), Variable(f"world_{kind}"), Variable(f"live_{kind}"))
            yield "if", node, checker.check(node)


def singleton_reference(node, context):
    """Interpret a singleton directly, with no Evaluator dispatch, frame placement or settlement."""
    if isinstance(node, Constant):
        value = node.value if isinstance(node.value, str) else torch.tensor([node.value])
        return Typed(value, type(node.value).__name__, 0, None)
    if isinstance(node, Variable):
        symbol, value = context.reads[node.name]
        return Typed(value, symbol.type, symbol.element_rank, None)
    reads = context.reads
    kind = sized_checker({name: reads[name][1].shape[-1] for name in SCHEMA if name in reads and SCHEMA[name] in VectorTypes}).check(node)
    poison = None
    if isinstance(node, FunctionCall):
        args = [singleton_reference(arg, context) for arg in node.arguments]
        spec = FUNCTION_SPECS[node.function_name]
        if spec.fixed_set:
            args = [args[0], Typed(torch.tensor([arg.value for arg in node.arguments[1:]]), "int", 1, None)]
        value = spec.eval_fn(args, context, node.arguments)
        if isinstance(value, KernelResult):
            value, poison = value.value, value.poison
    elif isinstance(node, IfThenElse):
        branch = node.true_branch if bool(singleton_reference(node.condition, context).value) else node.false_branch
        return singleton_reference(branch, context)
    elif isinstance(node, UnaryOp):
        value = singleton_reference(node.operand, context).value
        if node.op is OperatorType.STORAGE_FLOAT32:
            value = value.to(dtype=torch.float32)
        else:
            method = {"add": "pos", "sub": "neg", "not": "invert"}
            value = getattr(operator, method.get(node.op.name.lower(), node.op.name.lower()))(value)
    else:
        assert isinstance(node, BinaryOp)
        left, right = (singleton_reference(arg, context).value for arg in (node.left, node.right))
        method = {"div": "truediv", "neq": "ne", "gte": "ge", "lte": "le", "and": "and_", "or": "or_"}
        try:
            value = getattr(operator, method.get(node.op.name.lower(), node.op.name.lower()))(left, right)
        except RuntimeError:
            if node.op != OperatorType.MOD or kind != "int" or right != 0:
                raise
            value, poison = torch.zeros_like(left), torch.tensor([True])
    return Typed(value, kind, value.ndim - 1, poison)


def assert_bits(value, expected):
    torch.testing.assert_close(value, expected, rtol=0, atol=0, equal_nan=True)
    if value.is_floating_point():
        keep = ~value.isnan()
        assert torch.equal(value[keep].view(torch.uint8), expected[keep].view(torch.uint8))


def assert_parity(n, rows, width, node, trailing):
    evaluator, oracle = evaluators(n, rows, width)
    value = evaluator.settled(node)
    assert value.shape == (n, *rows, *trailing), (node, value.shape)
    if n == 1 and not rows:
        expected = singleton_reference(node, oracle[0].context)
        assert expected.poison is None or not expected.poison.any()
        assert_bits(value, expected.value)
    else:
        assert_bits(value, torch.cat([alone.settled(node) for alone in oracle]))


@pytest.mark.parametrize(("n", "rows"), [(1, ()), (2, ()), (3, ()), (2, (2,)), (2, (3,)), (3, (2,)), (3, (3,))])
@pytest.mark.parametrize("width", [2, 3])
def test_generated_in_domain_parity(n, rows, width):
    carries = (
        {REQUIRES_RANDOM, REQUIRES_DAY_LENGTH} if rows else {REQUIRES_RANDOM, REQUIRES_POSITIONS, REQUIRES_HISTORY, REQUIRES_DAY_LENGTH}
    )
    seen = set()
    for name, node, kind in cases(sized_checker(vector_widths(width)), carries, width):
        if kind == "tensor2d":
            trailing = (3, width)
        elif kind == "vec2f" or (kind in VectorTypes and name in FUNCTION_SPECS and FUNCTION_SPECS[name].shape == SHAPE_AGENT_ROWS):
            trailing = (2,)
        elif kind in VectorTypes or kind == "tensor1d":
            trailing = (2,) if isinstance(node, FunctionCall) and _one_hot_shape(node) else (width,)
        else:
            trailing = ()
        try:
            assert_parity(n, rows, width, node, trailing)
        except Exception as exc:
            raise AssertionError(f"{name}: {node}") from exc
        seen.add(name)
    assert set(OperatorType.__members__) | {"if"} <= seen


def _one_hot_shape(node):
    # A vector-producing function with only scalar operands uses the declared class
    # count (spatial functions have already been handled by the position rule).
    return (
        len(node.arguments) == 2
        and isinstance(node.arguments[1], Constant)
        and type(node.arguments[1].value) is int
        and all(isinstance(arg, Constant) or isinstance(arg, Variable) and SCHEMA[arg.name] == "int" for arg in node.arguments)
    )


@pytest.mark.parametrize("n", [2, 3])
def test_world_vectors_repeat_along_rows_when_all_extents_coincide(n):
    batch, _ = evaluators(n, (n,), n)
    for name, kind in WORLD_PAYLOADS.items():
        world_values = batch.context.get(f"live_{kind}")[:, 0, :]
        if world_values.shape[-1] == n:
            expected = torch.stack([world_values] * n, dim=1)
            assert_bits(batch.settled(Variable(name)), expected)


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("index", ["argmax(live_float, 0.0)", "gather(live_vecNi, 0)"])
def test_dynamic_index_per_world(n, index):
    assert_parity(n, (), n, PARSER.parse(f"gather(live_vecNf, {index})"), ())


@pytest.mark.parametrize("n", (2, 3))
@pytest.mark.parametrize("with_rows", (False, True))
@pytest.mark.parametrize(
    ("source", "element_shape"),
    [
        ("if live_bool then one_hot(0, 2) else one_hot(1, 2)", (2,)),
        ("where(live_bool, one_hot(0, 2), one_hot(1, 2))", (2,)),
        ("masked_set(one_hot(0, 2), one_hot(1, 2), live_bool)", (2,)),
        ("masked_add(one_hot(0, 2), one_hot(1, 2), live_bool)", (2,)),
        ("a + g", ()),
    ],
)
def test_coincident_axes(n, with_rows, source, element_shape):
    assert_parity(n, (n,) if with_rows else (), n, PARSER.parse(source), element_shape)


def test_rounding_variadic_is_bitwise_batch_independent():
    args = torch.tensor(
        [
            [-1.1258398, -1.1523602, -0.25057858],
            [-0.4338788, 0.84871036, 0.69200915],
            [-0.31601277, -2.1152194, 0.4680964],
            [-0.15771244, 1.4436601, 0.2660494],
            [0.16645534, 0.87438184, -0.14347385],
            [-0.11160933, 0.9318266, 1.2590092],
            [2.0049806, 0.053736903, 0.61805665],
            [-0.41280222, -0.8410648, -2.316042],
        ]
    )
    node = FunctionCall("sum", tuple(Variable(f"x{i}") for i in range(len(args))))

    def run(selection):
        values = {f"x{i}": v[selection] for i, v in enumerate(args)}
        frame = Frame(len(args[0][selection]), ())
        return Evaluator(frame, expression_context(frame, bars={}, vfs=values, temporal={})).settled(node)

    torch.testing.assert_close(run(slice(None)), torch.cat([run(slice(i, i + 1)) for i in range(3)]), rtol=0, atol=0, equal_nan=True)


# Argument and invalid values from the language contract, independent of the kernels.
# Generated vectors have width 2 or 3 and one_hot has 2 classes.
DOMAIN_EDGES = {
    "gather": (1, (-4, 4)),
    "scatter": (1, (-4, 4)),
    "one_hot": (0, (-4, 4)),
    "phase_sin": (1, (0, -4)),
    "phase_cos": (1, (0, -4)),
    "in_range": (1, (-4,)),
    "exp": (0, (100,)),
    "log": (0, (0, -4)),
    "sqrt": (0, (-4,)),
}


INT_OVERFLOW_EDGES = {OperatorType.ADD: 2**63 - 1, OperatorType.SUB: -(2**63), OperatorType.MUL: 2**63 - 1}


def domain_probes():
    checker = TypeChecker(SCHEMA)
    facts, symbols = function_facts()
    carries = {REQUIRES_RANDOM, REQUIRES_POSITIONS, REQUIRES_HISTORY}
    seen = set()
    for name, safe, kind in cases(checker, carries, 3):
        if isinstance(safe, FunctionCall) and name in DOMAIN_EDGES:
            args = safe.arguments
            i, edges = DOMAIN_EDGES[name]
        elif isinstance(safe, BinaryOp) and safe.op is OperatorType.MOD and kind == "int":
            args = (safe.left, safe.right)
            i, edges = 1, (0,)
        elif isinstance(safe, BinaryOp) and safe.op is OperatorType.POW and kind == "int":
            args = (safe.left, safe.right)
            i, edges = 1, (-4,)  # an int to a negative power has no int value
        elif isinstance(safe, BinaryOp) and safe.op in INT_OVERFLOW_EDGES and kind == "int":
            # World 1's left operand is at int64's edge, so the result leaves int64.
            args = (safe.left, safe.right)
            i, edges = 0, (INT_OVERFLOW_EDGES[safe.op],)
        elif isinstance(safe, UnaryOp) and safe.op is OperatorType.SUB and kind == "int":
            args = (safe.operand,)
            i, edges = 0, (-(2**63),)  # int64's minimum has no negation
        elif isinstance(safe, FunctionCall) and name == "abs" and kind == "int":
            args = safe.arguments
            i, edges = 0, (-(2**63),)
        else:
            continue
        arg_types = tuple(checker.check(arg) for arg in args)
        signature = (name, arg_types)
        if signature in seen:
            continue
        seen.add(signature)
        literal = {"int": int, "float": float}[arg_types[i]]
        for edge in edges:
            # Only world 1 takes the invalid edge. All others take the valid value 1.
            operand = IfThenElse(Variable("live_bool"), Constant(literal(1)), Constant(literal(edge)))
            if isinstance(safe, FunctionCall):
                changed = (*args[:i], operand, *args[i + 1 :])
                spec = FUNCTION_SPECS[name]
                assert not any(rule(name, changed, facts, symbols) for rule in spec.literal_rules), (name, changed)
                yield name, safe, replace(safe, arguments=changed)
            elif isinstance(safe, UnaryOp):
                yield name, safe, replace(safe, operand=operand)
            else:
                yield name, safe, replace(safe, **{("left", "right")[i]: operand})


def test_generated_domain_errors_are_world_local_and_discardable():
    covered = set()
    for name, safe, probe in domain_probes():
        batch, singles = evaluators(3, (), 3)
        with pytest.raises(ExpressionDomainError) as exc:
            batch.settled(probe)
        assert exc.value.worlds == (1,), probe
        with pytest.raises(ExpressionDomainError) as alone:
            singles[1].settled(probe)
        assert alone.value.worlds == (0,), probe
        left, right = (singleton_reference(probe, singles[i].context).value for i in (0, 2))
        assert_bits(singles[0].settled(probe), left)
        assert_bits(singles[2].settled(probe), right)
        fallback = singleton_reference(safe, singles[1].context).value
        guarded = IfThenElse(Variable("live_bool"), probe, safe)
        assert_bits(batch.settled(guarded), torch.cat((left, fallback, right)))
        covered.add(f"unary {name}" if isinstance(safe, UnaryOp) else name)
    operators = {OperatorType.MOD.name, OperatorType.POW.name, *(op.name for op in INT_OVERFLOW_EDGES), f"unary {OperatorType.SUB.name}"}
    assert covered == set(DOMAIN_EDGES) | operators | {"abs"}


def test_in_range_uses_each_worlds_radius():
    batch, alone = evaluators(3, (), 3)
    node = PARSER.parse('in_range("probe", g * 6.0)')
    assert batch.settled(node).tolist() == [False, True, True]
    assert torch.equal(batch.settled(node), torch.cat([world.settled(node) for world in alone]))


@pytest.mark.parametrize("source", ['distance_to_affordance("absent")', 'in_range("absent", 1.0)', 'direction_to_affordance("absent")'])
def test_a_context_without_the_affordance_layout_raises_naming_the_function(source):
    """No infinity, false or zero vector stands in for a layout the site did not serve."""
    frame = Frame(3, ())
    context = ExecutionContext(
        frame,
        {},
        CPU,
        torch.zeros((1, 2)),
        None,
        None,
        None,
        None,
        substrate=SUBSTRATE,
        day_length=None,
        variable_bounds=None,
        interactions=None,
        collection_read=None,
    )
    with pytest.raises(RuntimeError, match=rf"'{source.split('(')[0]}' was evaluated without the affordance layout"):
        Evaluator(frame, context).evaluate(PARSER.parse(source))


def test_only_literal_helpers_convert_tensors_to_python_scalars():
    import ast
    import inspect

    from townlet.world.expression import functions

    tree = ast.parse(inspect.getsource(functions))
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name not in {"_scalar_int", "_scalar_float"}:
            assert not any(
                isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"item", "dim", "numel"}
                for node in ast.walk(fn)
            ), fn.name


class PipelineDraws:
    """Batch the same per-world generator streams that the pipeline serves separately."""

    def __init__(self, seeds):
        self.rngs = [torch.Generator().manual_seed(seed) for seed in seeds]

    def uniform(self, name, like):
        return torch.cat([torch.rand(like[i : i + 1].shape, generator=rng) for i, rng in enumerate(self.rngs)])

    def normal(self, name, like):
        return torch.cat([torch.randn(like[i : i + 1].shape, generator=rng) for i, rng in enumerate(self.rngs)])


def test_generated_pipeline_boundary_agrees_with_each_batched_world():
    from types import SimpleNamespace

    from tests.test_townlet.helpers.execution_limits import declared_limits
    from tests.test_townlet.helpers.item_catalog import collection_manager
    from townlet.effects.context import ExecutionContext as PipelineContext
    from townlet.effects.executor import CommandExecutor
    from townlet.effects.scheduler import Scheduler
    from townlet.effects.schema import CommandNode, CommandType
    from townlet.vfs.collection_reads import batch_collection_read
    from townlet.vfs.collections import CollectionSpec
    from townlet.vfs.namespace import INTERACTION_PIPELINE, Namespace, bind_reads
    from townlet.vfs.profiles import CompiledItemProfile
    from townlet.vfs.schema import VariableDef

    n = width = 2
    source, _ = evaluators(n, (), width)
    frame = source.frame
    seeds = (41, 135)
    inputs = {}
    for name, (symbol, value) in source.context.reads.items():
        value = value.expand(n, *value.shape[1:]).clone()
        inputs[name] = symbol.type, value

    def declaration(name, kind, value):
        shape = list(value.shape[1:])
        return VariableDef(
            computed=False,
            bounds=BOUNDS.get(name) if kind == "float" else None,
            id=name,
            scope="agent",
            type="scalar" if kind == "float" else kind,
            dims=shape[0] if kind in {"vecNf", "vecNi"} else None,
            shape=shape if kind.startswith("tensor") else None,
            default=False if kind == "bool" else 0,
            lifetime="episode",
            readable_by=["engine"],
            writable_by=["engine"],
        )

    outputs = {kind: torch.zeros_like(value) for kind, value in inputs.values()}
    schema = [declaration(name, kind, value) for name, (kind, value) in inputs.items()]
    schema.extend(declaration(f"result_{kind}", kind, value) for kind, value in outputs.items())
    # The branch meter is registry state beside the inputs; `bars` holds its live view.
    items = collection_manager(specs=(CollectionSpec("agent", "agent", "probe", 2, ("box",)),), projection=None)
    registry, bars = meter_registry(
        {"branch": torch.full((n,), -1.0)},
        variables=schema,
        day_length=7,
        items_per_world=items.items_per_world,
        item_profiles={"box": CompiledItemProfile(profile_name="box", variables=[])},
    )
    items.vfs_registry = registry
    candidates = [items.spawn_item(world, "box", (0, 0), current_tick=0) for world in range(n)]
    assert all(candidates)
    assert items.collections.add(1, "probe", candidates[1], slot=1, owner=None)
    assert items.unplace(candidates[1].instance_id) is candidates[1]
    batch = batch_collection_read(items)

    def collection_read(operation, path, argument):
        if operation in {"located", "placed"}:
            return torch.tensor([True, False])
        if operation == "contains":
            # A batched reference has one candidate per world. Agent expressions
            # without a bound candidate cannot serve this operand.
            return torch.tensor([items.collections.contains(i, path, item, owner=None) for i, item in enumerate(candidates)])
        return batch(operation, path, argument)

    for name, (_, value) in inputs.items():
        registry.set(name, value, writer="engine")
    namespace = Namespace.of_registry(registry.variables.values(), item_profiles={})
    bound = bind_reads(frame, namespace.entries(INTERACTION_PIPELINE), {name: value for name, (_, value) in inputs.items()})
    positions, layout = source.context.agent_positions, source.context.affordance_layout
    executor = CommandExecutor()
    calls = []
    manager = SimpleNamespace(
        catalog={"probe": SimpleNamespace(scope="global")},
        scheduler=Scheduler(time_enabled=False, limits=declared_limits()),
        current_step=0,
        spawn_effect=lambda **kwargs: calls.append((kwargs["world"], kwargs["target_entity_id"])),
    )

    def run(command, world):
        executor.execute(
            command,
            PipelineContext(
                vfs_registry=registry,
                item_manager=items,
                self_index=candidates[world].vfs_index,
                self_is_item=True,
                target_index=world,
                agent_positions=positions,
                affordance_layout=layout,
                substrate=SUBSTRATE,
                rng=torch.Generator().manual_seed(seeds[world]),
                effect_manager=manager,
            ),
        )

    def modify(path, value):
        return CommandNode(type=CommandType.MODIFY, path=path, value_ast=value)

    yes, no = (modify("branch", Constant(v)) for v in (1.0, 0.0))
    seen = set()
    for name, node, kind in cases(sized_checker(vector_widths(width)), INTERACTION_PIPELINE.carries, width):
        key = (name, type(node), kind)
        if key in seen:
            continue
        seen.add(key)
        context = ExecutionContext(
            frame,
            bound,
            CPU,
            positions,
            layout,
            None,
            None,
            PipelineDraws(seeds),
            substrate=SUBSTRATE,
            variable_bounds=registry.variable_bounds,
            day_length=registry.day_length,
            interactions=None,
            collection_read=collection_read,
        )
        expected = Evaluator(frame, context).settled(node)
        # The runtime receives lowered programs. Exercise each command whose operand
        # type admits this result, not only float writes on the happy path.
        output = f"result_{kind}"
        write = modify(output, node)
        for world in range(n):
            before = registry.get(output, reader="engine").clone()
            run(write, world)
            actual = registry.get(output, reader="engine")
            assert actual.dtype == expected.dtype
            assert_bits(actual[world].reshape(-1), expected[world].reshape(-1))
            other = 1 - world
            assert_bits(actual[other].reshape(-1), before[other].reshape(-1))
        if kind == "bool":
            command = CommandNode(type=CommandType.IF, condition_ast=node, then_commands=(yes,), else_commands=(no,))
            for world in range(n):
                run(command, world)
            assert_bits(bars["branch"], expected.float())
        if kind in {"int", "float", "bool"}:
            match = expected[0].item()
            command = CommandNode(type=CommandType.SWITCH, switch_ast=node, case_asts=((Constant(match), (yes,)),), default_commands=(no,))
            for world in range(n):
                run(command, world)
            assert_bits(bars["branch"], (expected == match).float())
        if kind == "int" and read_paths(node):
            calls.clear()
            command = CommandNode(type=CommandType.SPAWN_EFFECT, effect_id="probe", target_ast=node, intensity=1.0)
            for world in range(n):
                run(command, world)
            assert calls == list(enumerate(expected.tolist())), node
    admitted = {spec.name for spec in FUNCTION_SPECS.values() if set(spec.requires) <= INTERACTION_PIPELINE.carries}
    assert admitted | set(OperatorType.__members__) | {"if"} == {name for name, _, _ in seen}


def test_tensornd_selection_requires_matching_declared_element_ranks():
    from townlet.vfs.namespace import GLOBAL_EXPRESSION, Namespace
    from townlet.world.expression.checked import ExpressionCheckError, Origin, check_expr

    namespace = Namespace(
        variables=[
            ("a", "global", "tensorNd", (2, 2)),
            ("b", "global", "tensorNd", (2, 2, 2)),
        ],
        item_profiles={},
    )
    for text in ("if true then a else b", "where(true, a, b)", "masked_set(a, b, true)"):
        with pytest.raises(ExpressionCheckError, match="Branch element ranks do not match"):
            check_expr(text, Origin.synthetic("fixture", "value"), GLOBAL_EXPRESSION, namespace)


@pytest.mark.parametrize(
    ("source", "bad_worlds", "expected"),
    [
        ("where(live_int == 0, live_int % live_int, 0) + 2", (0, 2), None),
        ("where(live_int != 0, 0, live_int % live_int) + 2", (0, 2), None),
        ("where(live_int == 0, 0, live_int % live_int) + 2", (), [2, 2, 2]),
        ("masked_add(2, live_int % live_int, live_int != 0)", (), [2, 2, 2]),
        ("masked_set(live_int % live_int, 2, live_int == 0)", (), [2, 0, 2]),
        # `and` / `or` select like `where`, in either operand order: an unmarked false
        # decides `and` and an unmarked true decides `or`, unmarked; otherwise P's mark
        # (P is marked in worlds 0 and 2) propagates.
        ("live_int != 0 and live_int % live_int == 0", (), [False, True, False]),  # false and P
        ("live_int % live_int == 0 and live_int != 0", (), [False, True, False]),  # P and false
        ("live_int == 0 and live_int % live_int == 0", (0, 2), None),  # true and P
        ("live_int % live_int == 0 and live_int == 0", (0, 2), None),  # P and true
        ("live_int == 0 or live_int % live_int == 0", (), [True, True, True]),  # true or P
        ("live_int % live_int == 0 or live_int == 0", (), [True, True, True]),  # P or true
        ("live_int != 0 or live_int % live_int == 0", (0, 2), None),  # false or P
        ("live_int % live_int == 0 or live_int != 0", (0, 2), None),  # P or false
        # Two marked operands decide nothing.
        ("live_int % live_int == 0 and live_int % live_int == 1", (0, 2), None),
    ],
)
def test_masks_select_poison_like_values(source, bad_worlds, expected):
    batch, _ = evaluators(3, (), 3)
    node = PARSER.parse(source)
    if bad_worlds:
        with pytest.raises(ExpressionDomainError) as exc:
            batch.settled(node)
        assert exc.value.worlds == bad_worlds
    else:
        assert batch.settled(node).tolist() == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("x > 0.0 and 1.0 / x > 0.5", [False, True]),
        ("1.0 / x > 0.5 and x > 0.0", [False, True]),
        ("x == 0.0 or 1.0 / x > 0.5", [True, True]),
        ("1.0 / x > 0.5 or x == 0.0", [True, True]),
    ],
)
def test_and_or_guard_a_float_division(source, expected):
    """A guard works in either operand order: an unmarked false `and` operand (an unmarked
    true `or` operand) discards the division by zero in world 0, as `where` and `if` do."""
    frame = Frame(2, ())
    context = expression_context(frame, bars={}, vfs={"x": torch.tensor([0.0, 1.0])}, temporal={})
    live = torch.tensor([True, True])
    assert Evaluator(frame, context).settled_live(PARSER.parse(source), site="guard", live=live).tolist() == expected
