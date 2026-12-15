"""Typed validation failures shared by the declaration schemas."""


class DuplicateIdentifierError(ValueError):
    """A repeated catalog member, also checked by source-aware declaration discovery."""
