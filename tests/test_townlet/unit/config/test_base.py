"""Tests for base configuration utilities."""

from pydantic import BaseModel, ValidationError

from townlet.config.base import format_validation_error


class TestFormatValidationError:
    """Test validation error formatting utility."""

    def test_format_includes_context(self):
        """Formatted error includes context string."""

        class TestConfig(BaseModel):
            required_field: int

        try:
            TestConfig()  # Missing required field
        except ValidationError as e:
            formatted = format_validation_error(e, "test.yaml")
            # Check context appears with exact casing preserved
            assert "test.yaml" in formatted
            assert "VALIDATION FAILED" in formatted

    def test_format_includes_error_details(self):
        """Formatted error includes Pydantic error details."""

        class TestConfig(BaseModel):
            required_field: int

        try:
            TestConfig()
        except ValidationError as e:
            formatted = format_validation_error(e, "test.yaml")
            assert "required_field" in formatted
            assert "required" in formatted.lower()

    def test_format_includes_helpful_guidance(self):
        """Formatted error includes guidance on how to fix."""

        class TestConfig(BaseModel):
            required_field: int

        try:
            TestConfig()
        except ValidationError as e:
            formatted = format_validation_error(e, "test.yaml")
            assert "templates" in formatted.lower()
            assert "specified" in formatted.lower()
            assert "no-defaults" in formatted.lower()

    def test_format_with_type_error(self):
        """Format error for type mismatches."""

        class TestConfig(BaseModel):
            number_field: int

        try:
            TestConfig(number_field="not_a_number")
        except ValidationError as e:
            formatted = format_validation_error(e, "learner.yaml")
            # Check context appears with exact casing preserved
            assert "learner.yaml" in formatted
            assert "number_field" in formatted

    def test_format_with_range_error(self):
        """Format error for range constraint violations."""
        from pydantic import Field

        class TestConfig(BaseModel):
            probability: float = Field(ge=0.0, le=1.0)

        try:
            TestConfig(probability=1.5)
        except ValidationError as e:
            formatted = format_validation_error(e, "config section")
            # Check context appears with exact casing preserved
            assert "config section" in formatted
            assert "probability" in formatted
