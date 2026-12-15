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
        "Element-wise over numeric scalars (`xor` over two bools). `fraction(x)` scales one variable by its declared "
        "bounds; it runs in global and agent variable expressions, drive terms, and effect, interaction and affordance "
        "pipelines (with an affordance's `available_when` and `requires`). Its argument is a variable that declares "
        "`bounds`, of any scope, or `item.<name>` where every profile the bound item can have bounds `<name>`."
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
    "Logic and masks": (
        "Use `is_null(owner)` to test whether a reference is empty and `not is_null(owner)` to test whether it is assigned. "
        "`gather` and `scatter` index elements inside each row. A literal index for either function or `one_hot` must lie "
        "between zero and the known width minus one. For example, `gather(one_hot(0, 3), 3)` fails at compile time because "
        "the last index is 2. Use [`type: int`](variables.md#integer-indices) for a changing index. "
        "The evaluator checks dynamic indices in the rows that use their results."
    ),
    "Sampling": (
        "`uniform` and `normal_dist` draw once per element of the context they run in, every element its own world's "
        "(S1): per world in a global expression or on a global rule target, per agent in an agent expression, an action "
        "write or on an agent target, per `[world, affordance]` row on an affordance target (the arguments are numbers). "
        "A literal-only call still draws once per element, never once for the batch. In VFS contexts each value is a "
        "pure function of the run seed, the episode, the tick, the draw site and its world and element, so a world's "
        "draws never depend on the batch size, on other worlds, or on the order of declarations. They run wherever the "
        "runtime carries randomness: global and agent variable expressions, action writes, transition rules (whose "
        "rule-level condition draws once for all its writes), effect and interaction pipelines; an item spawn predicate "
        "carries none and refuses. A draw is never a compile-time constant. A random expression variable is stored, "
        "never inlined into a write (the write reads the draw the observation showed); see "
        "[variables.md](variables.md#random-draws). Noise fields are deterministic in their inputs."
    ),
    "Temporal": (
        "History operators (`lag`, `delta`, `moving_average`, `ema`, `rate_of_change`, `rising_edge`, `falling_edge`) "
        "run only in global and agent variable expressions. Their first argument names a variable (a meter is one) "
        "or `tick`; window, depth and alpha are literals. Each reads the history of committed values, one per "
        "tick, which is episode-scoped and seeded with the value the argument held when the episode began. See "
        "[variables.md](variables.md#history-operators). `time_in_window(time, start, end)` uses the running level's "
        "resolved `day_length`. Every level using the expression must have an active clock."
    ),
    "Spatial": (
        "Vector inputs can be variables or expressions. Both points in a distance calculation must have the same width, "
        "as must the point and each candidate in `nearest`. The compiler reads widths from fixed vector types, `dims` and "
        "the last axis of `shape`. `one_hot` supplies its class count, `normalize` and `scatter` preserve the input width, "
        "and `direction_to_affordance` uses the substrate's position width. `if`, `where` and `masked_set` preserve a "
        "shared branch width. A `modify` value must have the width of its destination. "
        "The compiler reports known mismatches at the expression. The evaluator checks any remaining "
        "unknown widths. Integer and float vectors mix freely and distances are measured in float. "
        "For two scalars use `abs(a - b)`. To compare vectors, compare an element or a distance. "
        "Use `distance`, `manhattan_distance`, `within_radius`, `nearest` or `gather` to read a vector in an "
        "expression variable of type `scalar`, `int` or `bool`."
    ),
    "Affordance": (
        "`distance_to_affordance`, `direction_to_affordance` and `in_range` return one value per agent. They use the "
        "substrate's declared distance metric and boundary, taking the shortest path around a `wrap` axis and measuring "
        "in world units on a continuous substrate. A metric argument fails at compile time. Each agent reads its own "
        "world's layout from the first observation at `reset()`. Effect ticks read positions after movement.\n\n"
        "Use these functions in agent variables, agent reductions in global variables, drive terms, effect durations and hooks, "
        "item and custom action commands, and an affordance's commands, `available_when` and `requires`. Transition writes "
        "and rules, action `when` conditions, terminals and spawn predicates have no direct access to positions. Where "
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
        "`completed` and `interacted` read this step's interactions, one "
        "deployed-affordance slot per world that the action executor writes each step and clears at reset, so both read "
        "false at instant 0. `interaction_progress` reads the [unfinished fraction](variables.md#observe-an-unfinished-interaction) "
        "for the selected slot. All three work in an agent expression, a transition rule and a drive term (not a "
        "potential). An agent variable expression is evaluated after the step's interactions, so a self-`lag` counts "
        "consecutive interaction ticks: "
        '`streak: where(interacted("SLEEP"), lag(streak, 1) + 1, 0)`. A transition rule reads them at '
        "`resolve_affordance_access_and_occupancy` or a later phase, once this step's interactions have resolved; at an "
        "earlier phase they are unavailable, so the rule refuses at compile, naming the first phase where they can be "
        "read. `acted` reads this step's actions and is served only in a transition rule, at any phase; an action the "
        "level lacks refuses at compile, and one it declares but does not enable is never legal, so the call reads false "
        "there. Use a literal name declared by the pack. When a level omits the affordance, both interaction predicates "
        "read false and progress reads zero. The three interaction functions also work on an aspatial substrate."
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
        "collapses the batch axis. A literal has no batch axis, so a result built only from literals is unbatched:",
        "`one_hot(2, 3)` is `[3]`, `one_hot(slot, 3)` is `[batch, 3]` — except a random draw, which is one per row of",
        "its context even with literal arguments. The **Needs** column is the context a call needs; a consumer admits a",
        "call by it alone (every function whose needs the consumer's runtime does not carry refuses at compile, naming",
        "the consumer), and the VFS shape proof derives a call's row axis from the registry's shape rule, never from a",
        "hand-kept list: a position function is one row per agent, a draw is one per row of its context, an agent",
        "reduction is one row per world from a per-agent argument, every other function joins its arguments' axes.",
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
            needs = "; ".join(spec.requires) if spec.requires else "—"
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
