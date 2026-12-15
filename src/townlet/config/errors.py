"""Typed validation failures shared by the declaration schemas."""

from pydantic_core import ErrorDetails, InitErrorDetails


class DuplicateIdentifierError(ValueError):
    """A repeated catalog member, also checked by source-aware declaration discovery."""


def located_error(issue: ErrorDetails, location: tuple[str | int, ...]) -> InitErrorDetails:
    """Rebuild a validation error at a field path, preserving its inputs and constraints."""
    details = InitErrorDetails(type=issue["type"], loc=location, input=issue["input"])
    if "ctx" in issue:
        details["ctx"] = issue["ctx"]
    return details
