"""The filename contract for checkpoint-owned TensorBoard events."""

import re
from pathlib import Path

_SEGMENT_SUFFIX = re.compile(r"\.seg([0-9]{5,})\Z")


def event_segment_suffix(sequence: int) -> str:
    return f".seg{sequence:05d}"


def event_segment(path: Path) -> int:
    match = _SEGMENT_SUFFIX.search(path.name)
    if match is None or match[0] != event_segment_suffix(sequence := int(match[1])):
        raise ValueError(f"TensorBoard event file has no canonical checkpoint segment: {path}")
    return sequence
