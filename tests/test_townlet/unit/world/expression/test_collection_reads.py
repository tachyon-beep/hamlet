"""A collection argument denotes a declared member in the caller's world."""

from dataclasses import replace

import pytest
import torch

from tests.test_townlet.helpers.expression import expression_context
from townlet.universe.ast_codec import decode_expr, encode_expr
from townlet.vfs.collections import CollectionSpec
from townlet.vfs.namespace import (
    ACTION_PREDICATE,
    AFFORDANCE_PIPELINE,
    AGENT_EXPRESSION,
    ANY_ITEM,
    EFFECT_DURATION,
    EFFECT_PIPELINE,
    GLOBAL_EXPRESSION,
    INTERACTION_PIPELINE,
    REWARD_TERM,
    SPAWN_PREDICATE,
    TERMINAL_PREDICATE,
    TRANSITION_RULE,
    ItemBinding,
    Namespace,
)
from townlet.world.expression.checked import ExpressionCheckError, Origin, check_expr
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import FAMILY_COLLECTIONS, FUNCTION_SPECS, REQUIRES_COLLECTIONS

SATCHEL = CollectionSpec("traveller", "agent", "satchel", 3, ("flint", "reed"))
WORKSHOP = CollectionSpec("Workshop", "affordance", "inbox", 2, ("reed",))
CARTRIDGE = CollectionSpec("roller", "item", "cartridge", 1, ("flint",))
GROUPS = ("flint", "reed", "roller")
BOUND = INTERACTION_PIPELINE.with_item(ItemBinding.of_profile("roller"))


def _namespace(*specs: CollectionSpec) -> Namespace:
    return Namespace(variables=[("bag", "agent", "int", ())], item_profiles={}).with_collections(collections=specs, item_groups=GROUPS)


def _check(source, context, namespace):
    return check_expr(source, Origin.synthetic("<test>", "expression"), context, namespace)


@pytest.mark.parametrize(
    "context", [AGENT_EXPRESSION, ACTION_PREDICATE, INTERACTION_PIPELINE, AFFORDANCE_PIPELINE, EFFECT_PIPELINE, EFFECT_DURATION]
)
@pytest.mark.parametrize(
    "source,kind",
    [
        ("count(satchel)", "int"),
        ("count(Workshop.inbox, reed)", "int"),
        ("capacity(Workshop.inbox)", "int"),
        ("occupied(satchel, 2)", "bool"),
    ],
)
def test_names_and_slots_are_literals_with_no_implicit_registry_reads(source, kind, context):
    checked = _check(source, context, _namespace(SATCHEL, WORKSHOP))
    assert (checked.type, checked.rows, checked.reads) == (kind, "agent", frozenset())


@pytest.mark.parametrize("context", [GLOBAL_EXPRESSION, TRANSITION_RULE, SPAWN_PREDICATE, TERMINAL_PREDICATE, REWARD_TERM])
def test_unserved_context_cannot_reach_collections(context):
    with pytest.raises(ExpressionCheckError, match="does not carry"):
        _check("occupied(Workshop.inbox, 0)", context, _namespace(WORKSHOP))


def test_a_global_reduction_cannot_reach_hidden_collection_reads():
    with pytest.raises(ExpressionCheckError, match="does not carry"):
        _check("sum_over(count(satchel), where: true, empty: 0)", GLOBAL_EXPRESSION, _namespace(SATCHEL))


def test_cached_expression_context_equality_normalizes_only_an_unused_service():
    namespace = _namespace(SATCHEL)
    quiet = _check("true", BOUND, namespace)
    active = _check("count(satchel)", BOUND, namespace)
    assert quiet.matches_context(BOUND)
    assert active.matches_context(BOUND)
    unserved = replace(BOUND, carries=BOUND.carries - {REQUIRES_COLLECTIONS})
    assert not active.matches_context(unserved)
    assert not replace(active, context=unserved).matches_context(BOUND)
    assert not quiet.matches_context(replace(BOUND, self_item=None))
    assert not quiet.matches_context(EFFECT_PIPELINE.with_item(BOUND.item))


@pytest.mark.parametrize(
    "source,reason",
    [
        ("count(bag)", "collection"),
        ("count(inbox)", "collection"),
        ("capacity(Workshop)", "collection"),
        ("count(Workshop.inbox, typo)", "unknown item group"),
        ("count(Workshop.inbox, flint)", "holds"),
        ("count('satchel')", "unquoted"),
        ("count('Workshop.inbox')", "unquoted"),
        ("count(satchel, 'reed')", "unquoted"),
        ("count(satchel, item.reed)", "unquoted"),
        ("count(Workshop.inbox.next)", "unquoted"),
        ("occupied(satchel, 3)", "slot"),
        ("occupied(satchel, -1)", "slot"),
        ("occupied(satchel, 1.0)", "integer"),
        ("occupied(satchel, true)", "integer"),
        ("occupied(satchel, bag)", "integer"),
        ("occupied(satchel, 1 + 1)", "integer"),
        ("contains(satchel, 'item')", "unquoted"),
        ("contains(satchel, bag)", "item"),
        ("contains(satchel, item)", "bound item"),
        ("count(item.cartridge)", "bound item"),
        ("count()", "count"),
        ("capacity()", "capacity"),
        ("capacity(satchel, reed)", "capacity"),
        ("occupied(satchel)", "occupied"),
        ("contains(satchel)", "contains"),
    ],
)
def test_unproved_operands_are_refused_at_the_expression(source, reason):
    with pytest.raises(ExpressionCheckError, match=reason):
        _check(source, ACTION_PREDICATE, _namespace(SATCHEL, WORKSHOP, CARTRIDGE))


def test_bound_item_can_name_a_collection_or_be_tested_for_membership():
    namespace = _namespace(SATCHEL, CARTRIDGE)
    assert namespace.collection("item.cartridge", BOUND) == CARTRIDGE
    assert _check("count(item.cartridge, flint)", BOUND, namespace).type == "int"
    assert _check("contains(satchel, item)", ACTION_PREDICATE.with_item(ANY_ITEM), namespace).type == "bool"
    assert _check("bag", AGENT_EXPRESSION, namespace).type == "int"


@pytest.mark.parametrize("predicate", ["located", "placed"])
@pytest.mark.parametrize("context", [ACTION_PREDICATE, INTERACTION_PIPELINE, AFFORDANCE_PIPELINE, EFFECT_PIPELINE, EFFECT_DURATION])
def test_an_item_location_test_requires_the_bound_item_even_without_a_collection(predicate, context):
    source = f"{predicate}(item)"
    with pytest.raises(ExpressionCheckError, match="bound item"):
        _check(source, context, _namespace())
    checked = _check(source, replace(context, item=ANY_ITEM), _namespace())
    assert (checked.type, checked.rows, checked.reads) == ("bool", "agent", frozenset())
    assert checked.matches_context(replace(context, item=ANY_ITEM))


@pytest.mark.parametrize("predicate", ["located", "placed"])
@pytest.mark.parametrize(
    "context", [AGENT_EXPRESSION, GLOBAL_EXPRESSION, TRANSITION_RULE, SPAWN_PREDICATE, TERMINAL_PREDICATE, REWARD_TERM]
)
def test_an_unbound_profile_or_transition_cannot_query_item_location(predicate, context):
    with pytest.raises(ExpressionCheckError, match="bound item|does not carry"):
        _check(f"{predicate}(item)", context, _namespace())


@pytest.mark.parametrize("predicate", ["located", "placed"])
@pytest.mark.parametrize("argument", ["", "'item'", "item.charge", "target", "self", "satchel", "item, item", "1", "true"])
def test_an_item_location_test_requires_exactly_one_unquoted_item(predicate, argument):
    with pytest.raises(ExpressionCheckError, match=predicate):
        _check(f"{predicate}({argument})", BOUND, _namespace(SATCHEL))


def test_loop_element_and_original_owner_keep_separate_types_through_transport():
    other = CollectionSpec("reed", "item", "cartridge", 4, ("roller",))
    namespace = _namespace(CARTRIDGE, other)
    loop = replace(BOUND, item=ItemBinding.of_profile("reed"))
    assert namespace.collection("self.cartridge", loop) == CARTRIDGE
    assert namespace.collection("item.cartridge", loop) == other
    checked = _check("contains(self.cartridge, item) or occupied(item.cartridge, 2)", loop, namespace)
    assert decode_expr(encode_expr(checked, root=None), root=None, field_name="probe") == checked
    with pytest.raises(ExpressionCheckError, match="slot"):
        _check("occupied(self.cartridge, 2)", loop, namespace)
    with pytest.raises(ExpressionCheckError, match="holds"):
        _check("count(item.cartridge, flint)", loop, namespace)


@pytest.mark.parametrize("binding", [2, 8])
@pytest.mark.parametrize("bad", ["roller", [False], ["roller", "roller"], ["roller", "flint"]])
def test_checked_collection_reads_refuse_malformed_or_noncanonical_item_bindings(binding, bad):
    checked = _check("count(self.cartridge)", BOUND, _namespace(CARTRIDGE))
    wire = encode_expr(checked, root=None)
    wire[4][binding] = [bad]
    with pytest.raises(ValueError, match="item binding profiles"):
        decode_expr(wire, root=None, field_name="probe")


@pytest.mark.parametrize("parent", [AFFORDANCE_PIPELINE, INTERACTION_PIPELINE, EFFECT_PIPELINE])
def test_loop_without_an_original_item_cannot_forge_a_self_owner(parent):
    context = replace(parent, item=ItemBinding.of_profile("roller"))
    with pytest.raises(ExpressionCheckError, match="original item"):
        _check("count(self.cartridge)", context, _namespace(CARTRIDGE))
    assert _check("count(item.cartridge)", context, _namespace(CARTRIDGE)).type == "int"


@pytest.mark.parametrize("capacity,holds", [(2, ("flint",)), (1, ("reed",))])
def test_every_possible_owner_must_declare_the_same_collection_type(capacity, holds):
    other = CollectionSpec("reed", "item", "cartridge", capacity, holds)
    context = EFFECT_PIPELINE.with_item(ItemBinding(frozenset({"roller", "reed"})))
    with pytest.raises(ExpressionCheckError, match="cartridge"):
        _check("capacity(item.cartridge)", context, _namespace(CARTRIDGE, other))
    with pytest.raises(ExpressionCheckError, match="cartridge"):
        _check("capacity(item.cartridge)", context, _namespace(CARTRIDGE))
    matching = CollectionSpec("reed", "item", "cartridge", 1, ("flint",))
    assert _check("capacity(item.cartridge)", context, _namespace(CARTRIDGE, matching)).type == "int"
    with pytest.raises(ExpressionCheckError, match="cartridge"):
        _check("capacity(item.cartridge)", context.with_item(ANY_ITEM), _namespace(CARTRIDGE, matching))


@pytest.mark.parametrize(
    "source,call,value",
    [
        ("count(satchel)", ("count", "satchel", None), [2, 1]),
        ("count(Workshop.inbox, reed)", ("count", "Workshop.inbox", "reed"), [0, 1]),
        ("capacity(item.cartridge)", ("capacity", "item.cartridge", None), [1, 1]),
        ("occupied(satchel, 1)", ("occupied", "satchel", 1), [True, False]),
        ("contains(Workshop.inbox, item)", ("contains", "Workshop.inbox", "item"), [False, True]),
        ("located(item)", ("located", "item", None), [True, True]),
        ("placed(item)", ("placed", "item", None), [True, False]),
    ],
)
def test_evaluator_dispatches_only_proved_literal_arguments(source, call, value):
    received = []

    def read(operation, path, argument):
        received.append((operation, path, argument))
        return torch.tensor(value)

    checked = _check(source, BOUND, _namespace(SATCHEL, WORKSHOP, CARTRIDGE))
    frame = Frame(2, ())
    context = expression_context(frame, bars={}, vfs={}, temporal={}, collection_read=read)
    result = Evaluator(frame, context).evaluate(checked.ast)
    assert result.value.tolist() == value
    assert received == [call]


def test_an_incomplete_world_batch_cannot_be_broadcast_across_worlds():
    frame = Frame(2, ())
    context = expression_context(frame, bars={}, vfs={}, temporal={}, collection_read=lambda *args: torch.tensor([1]))
    checked = _check("count(satchel)", AGENT_EXPRESSION, _namespace(SATCHEL))
    with pytest.raises(ValueError, match="shape"):
        Evaluator(frame, context).evaluate(checked.ast)


def test_registry_exposes_all_collection_operations():
    assert {name for name, spec in FUNCTION_SPECS.items() if spec.family == FAMILY_COLLECTIONS} == {
        "count",
        "capacity",
        "occupied",
        "contains",
        "located",
        "placed",
    }
