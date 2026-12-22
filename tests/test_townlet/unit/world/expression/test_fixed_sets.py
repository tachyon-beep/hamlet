"""``one_of(code, 2, 5, 1000003)`` tests an integer against a fixed set, exactly and without work for each member."""

import pytest
import torch

from tests.test_townlet.helpers.command_pack import LEVEL, CommandRun, compile_pack, edit_yaml, member, write_command_pack
from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.expression import expression_context
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.world.expression.evaluator import BoundLiterals, Evaluator, FoldedEvaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.parser import ExpressionParser
from townlet.world.expression.type_checker import TypeChecker, TypeCheckError

SPARSE = (2, 5, 1_000_003)
LOW, HIGH = -(1 << 63), (1 << 63) - 1
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))]


def call(members) -> str:
    return f"one_of({', '.join(map(str, ('code', *members)))})"


def evaluate(text: str, codes: list[int], *, device: str = "cpu", bound: bool = True) -> list[bool]:
    ast = ExpressionParser().parse(text)
    frame = Frame(len(codes), ())
    where = torch.device(device)
    context = expression_context(frame, bars={}, vfs={"code": torch.tensor(codes, device=where)}, temporal={}, device=where)
    evaluator = Evaluator(frame, context)
    if bound:
        evaluator = FoldedEvaluator(frame, context, BoundLiterals([ast], device=where))
    return evaluator.settled(ast).tolist()


@pytest.mark.parametrize("bound", [True, False])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "members",
    [SPARSE, (1_000_003, 2, 5), (7,), (0, -1, -2), (1 << 53, (1 << 53) + 1), ((1 << 53) + 1,), (LOW, 0, HIGH), (LOW + 1, HIGH - 1), ()],
)
def test_membership_is_exact_beside_every_member(members, device, bound):
    around = sorted({n for m in (*members, 0) for n in (m - 1, m, m + 1) if LOW <= n <= HIGH} | {LOW, HIGH})
    assert evaluate(call(members), around, device=device, bound=bound) == [code in members for code in around]


def test_the_order_of_the_members_means_nothing():
    parse = ExpressionParser().parse
    assert parse("one_of(code, 5, -3, 2)") == parse("one_of(code, 2, 5, -3)")
    assert parse("one_of(code, 5, 2)") != parse("one_of(code, 5, 3)")


@pytest.mark.parametrize("wrong", ["one_of(real, 2)", "one_of(code, 2.0)", "one_of(code, true)", "one_of(flag, 1)", 'one_of(code, "2")'])
def test_only_integers_are_compared(wrong):
    with pytest.raises(TypeCheckError, match="one_of"):
        TypeChecker({"code": "int", "real": "float", "flag": "bool"}).check(ExpressionParser().parse(wrong))


def test_a_check_costs_the_same_for_three_members_and_a_thousand(monkeypatch):
    evaluated = []
    visit = Evaluator._evaluate
    monkeypatch.setattr(Evaluator, "_evaluate", lambda self, node: evaluated.append(node) or visit(self, node))
    counts = []
    for members in (SPARSE, range(0, 7000, 7)):
        evaluated.clear()
        assert evaluate(call(members), [0, 2, 7, 14]) == [code in members for code in (0, 2, 7, 14)]
        counts.append(len(evaluated))
    assert counts == [2, 2]  # The call and the code it asks about.


def test_the_prepared_set_grows_with_its_members_and_not_with_its_largest_code():
    ast = ExpressionParser().parse(call(SPARSE))
    prepared = BoundLiterals([ast], device=torch.device("cpu")).tensor_for(ast, torch.device("cpu"))
    assert prepared.tolist() == list(SPARSE)
    assert len(BoundLiterals([ast], device=torch.device("cpu"))) == 1  # The members are not stored a second time.


CODES = (2, 3, 5, 1_000_002, 1_000_003, -2)


def rule(name: str, target: str, value: str) -> dict:
    write = {"variable_id": target, "expression": value, "composition": "overwrite"}
    write.update(condition=None, clamp=None, phase=None, priority=None, telemetry_label=None)
    return {"id": name, "priority": None, "phase": "tick", "condition": None, "writes": [write]}


def code_pack(tmp_path, body: str = "one_of(seen, 2, 5, 1000003)"):
    """One named set decides what a report shows and whether a transaction raises an alert."""
    code = member("code", 0, type="int")
    report = {f"SAY_{at}": [{"modify": "code", "value": str(code)}] for at, code in enumerate(CODES)}
    pack = write_command_pack(tmp_path, report, members=[code, member("report"), member("alert")])
    append_rules(
        pack,
        [rule("fog", "report", "if flagged(code) then 9.0 else 1.0"), rule("alert", "alert", "where(flagged(code), 1.0, 0.0)")],
        pack / f"levels/{LEVEL}/rules.yaml",
    )
    flagged = {"name": "flagged", "parameters": {"seen": "int"}, "returns": "bool", "writes": [], "body": [{"return": body}]}
    edit_yaml(pack / "functions.yaml", lambda d: d["functions"]["functions"].append(flagged))
    return pack


def play(universe) -> list[tuple[float, ...]]:
    """Each world reports one of the codes, then lets the rules act on it."""
    run = CommandRun(universe, len(CODES)).step(*(f"SAY_{at}" for at in range(len(CODES))))
    return run.step(*["WAIT"] * len(CODES)).read("report", "alert")


def test_an_author_edits_one_set_and_both_uses_follow(tmp_path):
    hit, miss = (9.0, 1.0), (1.0, 0.0)
    pack = code_pack(tmp_path / "a")
    fresh = UniverseCompiler().compile(pack, use_cache=False)
    assert play(fresh) == [hit, miss, hit, miss, hit, miss]
    for _ in range(2):  # Written to the cache, then read back from it.
        assert play(UniverseCompiler().compile(pack)) == play(fresh)
    assert play(compile_pack(code_pack(tmp_path / "b", "one_of(seen, 3)"))) == [miss, hit, miss, miss, miss, miss]
    assert play(compile_pack(code_pack(tmp_path / "c", "one_of(seen)"))) == [miss] * 6

    reordered = compile_pack(code_pack(tmp_path / "d", "one_of(seen, 1000003, 5, 2)"))
    changed = compile_pack(code_pack(tmp_path / "e", "one_of(seen, 2, 5, 1000004)"))
    stamps = [universe.get_level(LEVEL).family_hashes["rules_hash"] for universe in (fresh, reordered, changed)]
    assert stamps[0] == stamps[1] != stamps[2]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("one_of(seen, 2, 5, 2)", "lists 2 more than once"),
        ("one_of(seen, 9223372036854775808)", "outside the int64 range"),
        ("one_of(seen, 2, seen + 1)", "integer literals"),
    ],
)
def test_a_set_that_is_not_fixed_or_repeats_itself_is_refused_at_its_line(tmp_path, body, message):
    with pytest.raises(CompilationError) as caught:
        compile_pack(code_pack(tmp_path, body))
    assert message in str(caught.value) and "functions.yaml:" in str(caught.value)
