"""No float accumulating scatter in the engine: those kernels add through atomics and are not deterministic on CUDA.

``scatter_add_`` and its relatives sum colliding indices in whatever order the GPU threads finish, so a float
result can differ in its last bits from run to run. Write each value to its own cell and reduce densely instead.
Integer accumulation is exact in any order, so an integer site may be exempted by name here.

This rule sees explicit calls only. The backward passes of ``gather`` and of mask or index assignment also
accumulate on CUDA; they stay deterministic while each source element is read once, which holds for the
learner's action gather and its masked writes today. test_cuda_training is the end-to-end witness.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[3] / "src" / "townlet"
ACCUMULATING = {"scatter_add", "scatter_add_", "index_add", "index_add_", "scatter_reduce", "scatter_reduce_", "index_reduce_"}
# (path relative to src/townlet, enclosing function): the call accumulates integers only.
INTEGER_SITES = {
    ("environment/token_publishers.py", "bind_dynamic_slots"),
    ("substrate/grid_fragments.py", "reduce_cells"),
    ("substrate/grid_geometry.py", "_walk"),
}


def _sites(tree: ast.AST, path: str) -> list[tuple[str, str, int]]:
    found: list[tuple[str, str, int]] = []

    def visit(node: ast.AST, function: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            accumulate = any(
                kw.arg == "accumulate" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False) for kw in node.keywords
            )
            if name in ACCUMULATING or (name in {"index_put", "index_put_", "put_"} and accumulate):
                found.append((path, function, node.lineno))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, "<module>")
    return found


def test_engine_has_no_float_accumulating_scatter() -> None:
    sites = []
    for file in sorted(SOURCE.rglob("*.py")):
        path = file.relative_to(SOURCE).as_posix()
        sites.extend(_sites(ast.parse(file.read_text(), filename=str(file)), path))
    offending = [f"{path}:{line} in {function}" for path, function, line in sites if (path, function) not in INTEGER_SITES]
    assert not offending, "accumulating scatter (nondeterministic on CUDA for floats): " + ", ".join(offending)
    assert {(path, function) for path, function, _ in sites} == INTEGER_SITES, "an exempt integer site no longer exists"


@pytest.mark.parametrize("operation", ["amin", "amax", "sum"])
def test_grid_reductions_reject_floating_inputs(operation: str) -> None:
    from townlet.substrate.grid_fragments import reduce_cells

    slots = torch.tensor([[0, 0, 1]])
    values = torch.tensor([[-2, 3, 1]])
    dest = torch.zeros((1, 2), dtype=torch.long)
    with pytest.raises(TypeError, match="integer"):
        reduce_cells(dest.float(), slots, values, operation)
    with pytest.raises(TypeError, match="integer"):
        reduce_cells(dest, slots, values.float(), operation)
    assert reduce_cells(dest, slots, values, operation).tolist() == {"amin": [[-2, 0]], "amax": [[3, 1]], "sum": [[1, 1]]}[operation]
