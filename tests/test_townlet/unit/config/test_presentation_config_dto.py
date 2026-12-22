"""Presentation is declared, not inferred: the `presentation.yaml` DTO.

A pack may declare how a meter or affordance is shown. The compiler validates the
optional declaration, but it enters no semantic hash. Each entry must specify all its fields.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from townlet.config.presentation_config import (
    AffordancePresentation,
    MeterPresentation,
    PresentationConfig,
)


def _minimal(**overrides):
    data = {
        "version": "1.0",
        "meters": {
            "money": {
                "label": "Money",
                "format": {"kind": "currency", "symbol": "$", "decimals": 0},
                "color": "#fbbf24",
                "critical_below": None,
                "critical_above": None,
            }
        },
        "affordances": {"EAT": {"label": "Eat", "icon": "\U0001f37d️", "color": None}},
    }
    data.update(overrides)
    return data


def test_minimal_showcase_declaration_parses() -> None:
    cfg = PresentationConfig.model_validate(_minimal())
    assert isinstance(cfg.meters["money"], MeterPresentation)
    assert cfg.meters["money"].format.kind == "currency"
    assert cfg.meters["money"].format.symbol == "$"
    assert isinstance(cfg.affordances["EAT"], AffordancePresentation)


def test_empty_sections_are_legal() -> None:
    """A pack may declare only affordance icons, or only meter formats."""
    cfg = PresentationConfig.model_validate({"version": "1.0", "meters": {}, "affordances": {}})
    assert cfg.meters == {}
    assert cfg.affordances == {}


@pytest.mark.parametrize(
    "fmt",
    [
        {"kind": "plain", "decimals": 2},
        {"kind": "percent", "decimals": 0},
        {"kind": "currency", "symbol": "€", "decimals": 2},
    ],
)
def test_the_three_format_kinds(fmt: dict) -> None:
    cfg = PresentationConfig.model_validate(
        _minimal(meters={"m": {"label": "M", "format": fmt, "color": "#000000", "critical_below": None, "critical_above": None}})
    )
    assert cfg.meters["m"].format.kind == fmt["kind"]


def test_currency_requires_symbol_and_plain_forbids_it() -> None:
    with pytest.raises(ValidationError):
        PresentationConfig.model_validate(
            _minimal(
                meters={
                    "m": {
                        "label": "M",
                        "format": {"kind": "currency", "decimals": 0},
                        "color": "#000",
                        "critical_below": None,
                        "critical_above": None,
                    }
                }
            )
        )
    with pytest.raises(ValidationError):
        PresentationConfig.model_validate(
            _minimal(
                meters={
                    "m": {
                        "label": "M",
                        "format": {"kind": "plain", "symbol": "$", "decimals": 0},
                        "color": "#000",
                        "critical_below": None,
                        "critical_above": None,
                    }
                }
            )
        )


def test_unknown_format_kind_is_rejected() -> None:
    with pytest.raises(ValidationError):
        PresentationConfig.model_validate(
            _minimal(
                meters={
                    "m": {
                        "label": "M",
                        "format": {"kind": "dollars", "decimals": 0},
                        "color": "#000",
                        "critical_below": None,
                        "critical_above": None,
                    }
                }
            )
        )


@pytest.mark.parametrize("missing", ["label", "format", "color", "critical_below", "critical_above"])
def test_a_declared_meter_entry_declares_every_field(missing: str) -> None:
    entry = {"label": "M", "format": {"kind": "plain", "decimals": 1}, "color": "#000000", "critical_below": None, "critical_above": None}
    del entry[missing]
    with pytest.raises(ValidationError):
        PresentationConfig.model_validate(_minimal(meters={"m": entry}))


@pytest.mark.parametrize("missing", ["label", "icon", "color"])
def test_a_declared_affordance_entry_declares_every_field(missing: str) -> None:
    entry = {"label": "Eat", "icon": "x", "color": None}
    del entry[missing]
    with pytest.raises(ValidationError):
        PresentationConfig.model_validate(_minimal(affordances={"EAT": entry}))


def test_stray_keys_fail_at_parse_time() -> None:
    with pytest.raises(ValidationError):
        PresentationConfig.model_validate(_minimal(theme="dark"))
    with pytest.raises(ValidationError):
        PresentationConfig.model_validate(
            _minimal(
                meters={
                    "m": {
                        "label": "M",
                        "format": {"kind": "plain", "decimals": 1},
                        "color": "#000",
                        "critical_below": None,
                        "critical_above": None,
                        "icon": "x",
                    }
                }
            )
        )


def test_version_is_required_and_pinned() -> None:
    data = _minimal()
    del data["version"]
    with pytest.raises(ValidationError):
        PresentationConfig.model_validate(data)
    with pytest.raises(ValidationError):
        PresentationConfig.model_validate(_minimal(version="2.0"))


def test_negative_decimals_rejected() -> None:
    with pytest.raises(ValidationError):
        PresentationConfig.model_validate(
            _minimal(
                meters={
                    "m": {
                        "label": "M",
                        "format": {"kind": "plain", "decimals": -1},
                        "color": "#000",
                        "critical_below": None,
                        "critical_above": None,
                    }
                }
            )
        )


def _meter(**fields):
    entry = {"label": "M", "format": {"kind": "plain", "decimals": 2}, "color": None, "critical_below": None, "critical_above": None}
    entry.update(fields)
    return PresentationConfig.model_validate(_minimal(meters={"m": entry})).meters["m"]


def test_color_null_declares_the_viewer_colour_by_value() -> None:
    assert _meter(color=None).color is None


@pytest.mark.parametrize(
    "color", ["#fff", "#ffff", "#fbbf24", "#fbbf24cc", "rebeccapurple", "Red", "rgb(1, 2, 3)", "hsl(120 50% 50%)", "oklch(0.7 0.1 200)"]
)
def test_a_css_colour_is_accepted(color: str) -> None:
    assert _meter(color=color).color == color


@pytest.mark.parametrize("color", ["", "#12", "#12345", "fbbf24", "money-gold", "rgb(1, 2, 3", "url(x)", "#fbbf24; x"])
def test_a_colour_that_is_not_css_refuses_at_parse(color: str) -> None:
    with pytest.raises(ValidationError, match="is not a CSS colour"):
        _meter(color=color)


def test_critical_thresholds_are_finite_numbers_or_null() -> None:
    entry = _meter(critical_below=0.2, critical_above=0.9)
    assert (entry.critical_below, entry.critical_above) == (0.2, 0.9)
    for field in ("critical_below", "critical_above"):
        for bad in (float("nan"), float("inf"), "low"):
            with pytest.raises(ValidationError):
                _meter(**{field: bad})


def test_an_affordance_colour_follows_the_same_css_rule_as_a_meter_colour() -> None:
    entry = {"label": "Eat", "icon": "x", "color": "#336699"}
    assert PresentationConfig.model_validate(_minimal(affordances={"EAT": entry})).affordances["EAT"].color == "#336699"
    with pytest.raises(ValidationError, match="is not a CSS colour"):
        PresentationConfig.model_validate(_minimal(affordances={"EAT": entry | {"color": "bed-purple"}}))
