#!/usr/bin/env python3
"""Render the expression-function reference in ``docs/config-schemas/expressions.md`` from the registry.

The table between the ``BEGIN GENERATED`` / ``END GENERATED`` markers is the
``FUNCTION_SPECS`` registry (``src/townlet/world/expression/functions.py``) rendered one
row per function, grouped by family. The registry is the only authority on which
functions exist and what they return; this script keeps the document from drifting
away from it.

    uv run python scripts/gen_expression_functions_doc.py          # rewrite the block
    uv run python scripts/gen_expression_functions_doc.py --check  # exit 1 when it is stale

``tests/test_townlet/unit/world/expression/test_expression_functions_doc.py`` runs the
check so a registry change without a regenerated document fails CI.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from townlet.world.expression.functions import FAMILY_ORDER, FUNCTION_SPECS, FunctionSpec

REPO_ROOT = Path(__file__).resolve().parent.parent
DOC_PATH = REPO_ROOT / "docs" / "config-schemas" / "expressions.md"
BEGIN_MARKER = "<!-- BEGIN GENERATED: expression-functions (scripts/gen_expression_functions_doc.py) -->"
END_MARKER = "<!-- END GENERATED: expression-functions -->"

FAMILY_NOTES: dict[str, str] = {
    "Math": (
        "Over numbers (`xor` over two bools). `floor`, `ceil` and `round` also take a vector. "
        "`fraction(x)` scales one variable by its declared "
        "bounds. For `fraction(item.<name>)`, declare `bounds` on that member in every item group the expression "
        "can reach. An item action predicate checks its candidate groups. A program checks its own group, "
        "a collection loop checks the groups the collection holds, and an item-scoped effect checks all item groups."
    ),
    "Statistics": "Reduced across the *arguments*, never across agents: `mean(energy, health)` is each agent's own mean.",
    "Agent reductions": (
        "Each call selects agents in the current world and returns one scalar for that world. "
        "`mean_over(health, where: health > 0.0, empty: 0.0)` returns the mean health of agents with positive health "
        "or `0.0` if none qualify. The value must vary per agent. Both clauses are required. "
        "`where:` takes a boolean expression and `empty:` takes a world scalar of the result type. "
        "Use `where: true` to include every agent. Each world currently contains one agent. "
        "Write a reduction in a global expression variable or a transition rule with a global or affordance target. "
        "Other consumers can read a stored global by name. See [variables.md](variables.md#agent-reductions)."
    ),
    "Collections": (
        "Use unquoted collection paths. For example, `count(kit)` counts all items in the agent's `kit`, "
        "and `count(Workshop.inbox, reed)` counts reeds in the Workshop's `inbox`. The requested item group must "
        "appear in that collection's `holds` list. `occupied(kit, 0)` tests the first slot. Supply an integer literal "
        "between zero and the capacity minus one.\n\n"
        "See [named collections](#named-collections) for examples and [expression sites](#what-each-expression-can-read) "
        "for the available context. Each read uses the collection in its own world. "
        "A predicate or command with a bound item can test `contains(kit, item)` or read a collection on the item "
        "itself, for example `count(item.contents) < capacity(item.contents)`. Every possible owner must declare "
        "that member with the same capacity and allowed item groups.\n\n"
        "Inside a collection loop, `item` names the current element. Inside `spawn_item.do` it names the new item. "
        "An item pipeline keeps its original item as "
        "`self` for collection paths. For example, `contains(self.contents, item)` tests whether the original item's "
        "`contents` includes the current element. A loop started without an item owner cannot use `self.contents`.\n\n"
        "Use `placed(item)` to test for a free-standing item on the ground. `located(item)` also accepts an item "
        "attached to an agent or to another item with a spatial origin. Both return false for an item with no "
        "spatial origin. Collection membership alone leaves both predicates unchanged."
    ),
    "Logic and masks": (
        "Use `is_null(owner)` to test whether a reference is empty and `not is_null(owner)` to test whether it is assigned. "
        "`gather` and `scatter` index elements inside each row. A literal index for either function or `one_hot` must lie "
        "between zero and the known width minus one. For example, `gather(one_hot(0, 3), 3)` fails at compile time because "
        "the last index is 2. See [constant indices and guards](#world-axis) for computed indices. "
        "Use [`type: int`](variables.md#integer-indices) for a changing index. "
        "The evaluator checks dynamic indices in the rows that use their results.\n\n"
        "**Test a code against a fixed list** with `one_of(code, 2, 5, 1000003)`. The code and every member are integers. "
        "Members are literals and none may repeat. The members are sorted once at launch, so a check costs one short search "
        "and a large code takes no extra storage. To use one list in several places, name it in a [function](functions.md) "
        "and edit it there.\n\n"
        "```yaml\n"
        "- name: flagged\n"
        "  parameters: {seen: int}\n"
        "  returns: bool\n"
        "  writes: []\n"
        "  body:\n"
        '    - {return: "one_of(seen, 2, 5, 1000003)"}\n'
        "```\n\n"
        "`if flagged(code) then 9 else code` hides those codes in a report. `flagged(code)` in a rule's condition acts on "
        "the same ones. For a list that changes while the experiment runs, use a [collection](#named-collections)."
    ),
    "Sampling": (
        "`uniform` and `normal_dist` take numeric arguments and draw once per element, even when all arguments are literals. "
        "A global expression or global rule target gets one draw per world. An agent expression, action write or agent "
        "target gets one draw per agent. An affordance target gets one draw per `[world, affordance]` row. "
        "In VFS expressions the run seed, episode, tick, draw site, world and element determine each draw. "
        "Changing the batch size, other worlds or declaration order leaves that draw unchanged. The "
        "[context table](#what-each-expression-can-read) lists where draws are available. A transition rule's "
        "condition draws once for all its writes. Item selection and spawn predicates reject direct draws. "
        "A random expression variable stores the draw that the observation showed. A write reading that variable "
        "uses the stored value. See [random draws](variables.md#random-draws). Noise fields are deterministic in their inputs."
    ),
    "Temporal": (
        "History operators (`lag`, `delta`, `moving_average`, `ema`, `rate_of_change`, `rising_edge`, `falling_edge`) "
        "run only in global and agent variable expressions. Their first argument names a variable (a meter is one) "
        "or `tick`; window, depth and alpha are literals. Each reads the history of committed values, one per "
        "tick, which is episode-scoped and seeded with the value the argument held when the episode began. See "
        "[variables.md](variables.md#history-operators). `time_in_window(time, start, end)` uses the running level's "
        "resolved `day_length`. Every level using the expression must have an active clock. "
        "Use the signed 64-bit engine `tick` or an integer variable to keep adjacent ticks distinct. "
        "The window includes its start and excludes its end. A wrap can cross midnight."
    ),
    "Spatial": (
        "Vector inputs can be variables or expressions. Both points in a distance calculation must have the same width, "
        "as must the point and each candidate in `nearest`. The compiler reads widths from fixed vector types, `dims` and "
        "the last axis of `shape`. `vector` has one element per argument and `one_hot` supplies its class count. "
        "`normalize`, `scatter` and the rounding functions preserve the input width, "
        "and `direction_to_affordance` uses the substrate's position width. `if`, `where` and `masked_set` preserve a "
        "shared branch width. A `modify` value must have the width of its destination. "
        "The compiler reports known mismatches at the expression. The evaluator checks any remaining "
        "unknown widths, except that [`+` and `-`](#vector-arithmetic) refuse one. "
        "Integer and float vectors mix freely and distances are measured in float. "
        "For two scalars use `abs(a - b)`. To compare vectors, compare an element or a distance. "
        "Use `distance`, `manhattan_distance`, `within_radius`, `nearest` or `gather` to read a vector in an "
        "expression variable of type `scalar`, `int` or `bool`."
    ),
    "Affordance": (
        "`distance_to_affordance`, `direction_to_affordance` and `in_range` return one value per agent. They use the "
        "substrate's declared distance metric and boundary, taking the shortest path around a `wrap` axis and measuring "
        "in world units on a continuous substrate. Each agent reads its own world's layout from the first observation "
        "at `reset()`. Effect ticks read positions after movement.\n\n"
        '**Two distance readings.** Pass a literal `"manhattan"`, `"euclidean"` or `"chebyshev"` to '
        "`distance_to_affordance` to select the metric for one reading. For displacement (3, 4), "
        '`distance_to_affordance("SLEEP", "manhattan")` reads 7 and `distance_to_affordance("SLEEP", "euclidean")` '
        "reads 5. Both measure the same boundary-adjusted displacement directly. `in_range`, direction, "
        "reach and visibility keep the metric declared by the substrate. When a target can be undeployed, "
        'supply a fallback after the metric, as in `distance_to_affordance("EAT", "euclidean", -1.0)`.\n\n'
        "Use these functions in agent variables, agent reductions in global variables, drive terms, effect durations and hooks, "
        "item action `where` predicates, item and custom action commands, and an affordance's commands, `available_when` "
        "and `requires`. Transition writes and rules, custom action `when` conditions, terminals and spawn predicates "
        "have no direct access to positions. Where "
        "their scope permits, read a stored agent expression variable by name.\n\n"
        "**Sharing a read across levels.** Suppose only the second level deploys `EAT` in `level.enabled_affordances`. "
        'The shared expression `distance_to_affordance("EAT", -1.0)` returns `-1.0` on the first level and the measured '
        "distance on the second. For a two-axis substrate, declare a `vec2f` variable `idle_heading` and write "
        '`gather(direction_to_affordance("EAT", idle_heading), 0)` to read its first component on the first level '
        "and the measured direction's first component on the second. The fallback vector keeps its values without "
        "normalization. Integer fallbacks convert to float32. When the agent stands on the target, both measurements "
        "are zero. "
        '`in_range("EAT", 2.0)` reads false without a deployment.\n\n'
        "Without a fallback, the compiler reports every level missing the position at the authored expression. "
        "It checks shared variables, effects, item commands and custom action commands against every level, even if a "
        "level cannot run the command. It checks a level's own expressions against that level. An outer `if` or `where` "
        "cannot supply a missing position. The fallback is checked and evaluated even when the target exists, so draws "
        "still run. Only a selected fallback propagates its domain errors. An unknown name or an aspatial substrate "
        "always fails a geometry read at compile time.\n\n"
        "`completed` and `interacted` identify this step's resolved offer, one per world. "
        "`interrupted` identifies the unfinished offer that lost progress, even if a different offer ran this step. "
        "All three read false at reset. `interaction_progress` reads the "
        "[unfinished fraction](variables.md#observe-an-unfinished-interaction) "
        "for the selected slot. All four work in an agent expression, a transition rule and a drive term (not a "
        "potential). An agent variable expression is evaluated after the step's interactions, so a self-`lag` counts "
        "consecutive interaction ticks: "
        '`streak: where(interacted("SLEEP"), lag(streak, 1) + 1, 0)`. A transition rule reads them at '
        "`resolve_affordance_access_and_occupancy` or a later phase, once this step's interactions have resolved; at an "
        "earlier phase they are unavailable, so the rule refuses at compile, naming the first phase where they can be "
        "read. `acted` reads this step's actions and is served only in a transition rule, at any phase; an action the "
        "level lacks refuses at compile, and one it declares but does not enable is never legal, so the call reads false "
        "there. Use a literal name declared by the pack. When a level omits the affordance, the interaction predicates "
        "read false and progress reads zero. These functions also work on an aspatial substrate."
    ),
}


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def render_table(specs: dict[str, FunctionSpec]) -> str:
    """Render the registry as Markdown, grouped by ``FAMILY_ORDER``."""
    unknown_families = {spec.family for spec in specs.values()} - set(FAMILY_ORDER)
    if unknown_families:
        raise ValueError(f"FUNCTION_SPECS names families outside FAMILY_ORDER: {sorted(unknown_families)}")
    missing_notes = set(FAMILY_ORDER) - set(FAMILY_NOTES)
    if missing_notes:
        raise ValueError(f"FAMILY_NOTES lacks an entry for: {sorted(missing_notes)}")

    lines: list[str] = [
        f"{len(specs)} functions are registered. A scalar-typed result (`int`, `float`, `bool`) keeps the batch axis of its",
        "per-agent inputs; a vector-typed result (`vec2f`, `vec3f`, `vecNf`) keeps it in front of the vector axis. No function",
        "collapses the batch axis. A literal has no batch axis. For example, `one_hot(2, 3)` is `[3]` and",
        "`one_hot(slot, 3)` is `[batch, 3]`. The **Needs** column lists the context each call needs.",
        "The compiler rejects calls where the runtime lacks that context. The registry's shape rule determines",
        "each call's row axis. Position and collection reads have one row per agent. A draw has one row per row of",
        "its context even with literal arguments. An agent reduction takes a per-agent argument and returns",
        "one row per world. Every other function joins its arguments' axes.",
        "",
    ]
    for family in FAMILY_ORDER:
        members = sorted((spec for spec in specs.values() if spec.family == family), key=lambda spec: spec.name)
        if not members:
            continue
        lines.append(f"### {family}")
        lines.append("")
        lines.append(FAMILY_NOTES[family])
        lines.append("")
        lines.append("| Function | Returns | What it computes | Needs |")
        lines.append("|---|---|---|---|")
        for spec in members:
            if spec.requires:
                needs = ", ".join(spec.requires)
            else:
                needs = "—"
            lines.append(f"| `{_cell(spec.signature)}` | {_cell(spec.returns)} | {_cell(spec.summary)} | {_cell(needs)} |")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def splice(document: str, table: str) -> str:
    """Replace the generated block in ``document`` with ``table``."""
    begin = document.find(BEGIN_MARKER)
    end = document.find(END_MARKER)
    if begin < 0 or end < 0 or end < begin:
        raise ValueError(f"{DOC_PATH} lacks the generated-block markers {BEGIN_MARKER!r} / {END_MARKER!r}")
    head = document[: begin + len(BEGIN_MARKER)]
    tail = document[end:]
    return f"{head}\n{table}{tail}"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="exit 1 instead of writing when the document is stale")
    args = parser.parse_args(argv)

    current = DOC_PATH.read_text(encoding="utf-8")
    rendered = splice(current, render_table(FUNCTION_SPECS))
    if rendered == current:
        print(f"{DOC_PATH.relative_to(REPO_ROOT)} is current ({len(FUNCTION_SPECS)} functions)")
        return 0
    if args.check:
        print(f"{DOC_PATH.relative_to(REPO_ROOT)} is stale; run scripts/gen_expression_functions_doc.py", file=sys.stderr)
        return 1
    DOC_PATH.write_text(rendered, encoding="utf-8")
    print(f"rewrote the generated block in {DOC_PATH.relative_to(REPO_ROOT)} ({len(FUNCTION_SPECS)} functions)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
