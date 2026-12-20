"""Per-allocation budgets for live tensors and compiled lookup indexes."""

MAX_TENSOR_ELEMENTS = 1_000_000
MAX_INDEX_ENTRIES = 1_000_000


def check_history_storage(key: str, worlds: int, depth: int) -> None:
    """Check the actual ring, including the batch width, before creating it."""
    elements = worlds * depth
    if elements > MAX_TENSOR_ELEMENTS:
        raise ValueError(
            f"History for {key!r} needs {worlds} worlds × {depth} samples = {elements} elements "
            f"(VFS tensor budget {MAX_TENSOR_ELEMENTS}). Reduce the depth or batch width."
        )
