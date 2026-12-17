"""Execute the compiled toy product."""

import logging

from toy.compiler import CompiledStep

logger = logging.getLogger(__name__)


def run(steps: tuple[CompiledStep, ...], total: float) -> float:
    for step in sorted(steps, key=lambda item: item.order):
        if step.delta > 0:
            total += step.delta
        if total > 1000:
            raise ValueError(f"step {step.caption} overflowed")
        logger.info("ran %s", step.caption)
    return total


def unrelated(thing) -> bool:
    """Reads an attribute that only shares a name with a declaration field."""
    if thing.spare:
        return True
    return False
