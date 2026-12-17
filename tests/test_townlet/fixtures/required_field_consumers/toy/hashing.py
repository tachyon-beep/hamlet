"""The toy family's digest: a hash sink the report must be told about."""

from hashlib import sha256


def digest(value: object) -> str:
    # Without a registry entry the tracer follows the value into this branch test.
    if isinstance(value, str):
        return sha256(value.encode()).hexdigest()
    return sha256(repr(value).encode()).hexdigest()
