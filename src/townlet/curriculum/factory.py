"""Construct the training completion manager."""

from townlet.curriculum.static import StaticCurriculum


def build_curriculum() -> StaticCurriculum:
    """Create a separate completion owner for one population."""
    return StaticCurriculum()
