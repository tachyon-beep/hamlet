"""Base configuration utilities for UNIVERSE_AS_CODE validation.

Provides common utilities for loading and validating configuration files.
Follows no-defaults principle: all behavioral parameters must be explicit.
"""

from pydantic import ValidationError


def format_validation_error(error: ValidationError, context: str) -> str:
    """Format Pydantic ValidationError with helpful context.

    Transforms cryptic Pydantic errors into actionable error messages for operators.
    Follows UNIVERSE_AS_CODE principle: errors should guide operators to fix configs.

    Args:
        error: Pydantic validation error from DTO instantiation
        context: Context string (e.g., "learner.yaml", "environment section")

    Returns:
        Formatted error message with fix suggestions and template references

    Example:
        >>> try:
        ...     TrainingConfig()  # Missing required fields
        ... except ValidationError as e:
        ...     print(format_validation_error(e, "learner.yaml"))
        ❌ learner.yaml VALIDATION FAILED

        [Pydantic error details]

        All parameters must be explicitly specified.
        See docs/config-schemas/ for declaration references.
    """
    lines = [
        f"❌ {context} VALIDATION FAILED",
        "",
        str(error),
        "",
        "All parameters must be explicitly specified (no-defaults principle).",
        "Each parameter affects universe behavior and must be consciously chosen.",
        "",
        "Fix: Add missing/invalid fields to your config YAML.",
        "Reference: See configs/templates/ for annotated examples.",
    ]
    return "\n".join(lines)
