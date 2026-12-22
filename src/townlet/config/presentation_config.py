"""Presentation configuration — how an observer SHOWS a universe, declared by the pack.

The `presentation` declaration is an **observer-only** surface. The universe compiler
discovers it by content like every other pack-scope family, resolves its meter and affordance
references against the pack (an entry for something the pack does not declare is a located
compile refusal), and carries the parsed config on the artifact as
`CompiledUniverse.presentation`. The live-inference server forwards that to the frontend. Nothing
here enters a compiled hash or a checkpoint gate. Its absence is the honest default — every meter
renders from its declared bounds, uniformly, and no site may infer presentation from a variable's
name.

A pack that opts in declares presentation per meter and per affordance. Each entry must
specify all its fields. Only the `currency` format carries a symbol. A meter's
`critical_below` / `critical_above` are the viewer's critical cue, in the variable's own units
and inside its declared bounds; null declares no cue on that side. They change nothing the
agent sees or the engine does: an ending is an authored terminal.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictFloat, StrictInt

__all__ = [
    "PlainFormat",
    "PercentFormat",
    "CurrencyFormat",
    "MeterFormat",
    "MeterPresentation",
    "AffordancePresentation",
    "PresentationConfig",
]


class PlainFormat(BaseModel):
    """Render the raw value with a fixed number of decimals."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["plain"] = Field(description="Format kind")
    decimals: StrictInt = Field(ge=0, description="Decimal places shown")


class PercentFormat(BaseModel):
    """Render the value as a percentage of the meter's declared range."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["percent"] = Field(description="Format kind")
    decimals: StrictInt = Field(ge=0, description="Decimal places shown")


class CurrencyFormat(BaseModel):
    """Render the raw value prefixed with a currency symbol (showcase packs only)."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["currency"] = Field(description="Format kind")
    symbol: str = Field(min_length=1, description="Currency symbol shown before the value")
    decimals: StrictInt = Field(ge=0, description="Decimal places shown")


MeterFormat = Annotated[PlainFormat | PercentFormat | CurrencyFormat, Field(discriminator="kind")]


#: CSS named colours (CSS Color Module Level 4), plus ``transparent``.
_CSS_COLOR_NAMES = frozenset("""
    aliceblue antiquewhite aqua aquamarine azure beige bisque black blanchedalmond blue blueviolet brown
    burlywood cadetblue chartreuse chocolate coral cornflowerblue cornsilk crimson cyan darkblue
    darkcyan darkgoldenrod darkgray darkgreen darkgrey darkkhaki darkmagenta darkolivegreen darkorange
    darkorchid darkred darksalmon darkseagreen darkslateblue darkslategray darkslategrey darkturquoise
    darkviolet deeppink deepskyblue dimgray dimgrey dodgerblue firebrick floralwhite forestgreen fuchsia
    gainsboro ghostwhite gold goldenrod gray green greenyellow grey honeydew hotpink indianred indigo
    ivory khaki lavender lavenderblush lawngreen lemonchiffon lightblue lightcoral lightcyan
    lightgoldenrodyellow lightgray lightgreen lightgrey lightpink lightsalmon lightseagreen lightskyblue
    lightslategray lightslategrey lightsteelblue lightyellow lime limegreen linen magenta maroon
    mediumaquamarine mediumblue mediumorchid mediumpurple mediumseagreen mediumslateblue
    mediumspringgreen mediumturquoise mediumvioletred midnightblue mintcream mistyrose moccasin
    navajowhite navy oldlace olive olivedrab orange orangered orchid palegoldenrod palegreen
    paleturquoise palevioletred papayawhip peachpuff peru pink plum powderblue purple rebeccapurple red
    rosybrown royalblue saddlebrown salmon sandybrown seagreen seashell sienna silver skyblue slateblue
    slategray slategrey snow springgreen steelblue tan teal thistle tomato turquoise violet wheat white
    whitesmoke yellow yellowgreen transparent
    """.split())
_CSS_HEX = re.compile(r"#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})")
_CSS_FUNCTION = re.compile(r"(?:rgba?|hsla?|hwb|lab|lch|oklab|oklch)\([^()]*\)")


def _require_css_colour(color: str | None) -> str | None:
    if color is None:
        return None
    if color.lower() in _CSS_COLOR_NAMES or _CSS_HEX.fullmatch(color) or _CSS_FUNCTION.fullmatch(color):
        return color
    raise ValueError(
        f"color {color!r} is not a CSS colour: use a hex colour (#rgb, #rrggbb, with optional alpha), "
        "a CSS named colour, an rgb()/hsl()-style function, or null for the viewer's own neutral or by-value colour"
    )


#: A CSS colour, or null: the author declares none and the viewer says so by its neutral style.
DeclaredColour = Annotated[str | None, AfterValidator(_require_css_colour)]


class MeterPresentation(BaseModel):
    """How one meter is shown. Keyed by meter name in `PresentationConfig.meters`."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, description="Display label")
    format: MeterFormat = Field(description="Value format")
    color: DeclaredColour = Field(description="CSS colour for the meter's bar, or null: the viewer colours the bar by its value")
    critical_below: StrictFloat | None = Field(
        allow_inf_nan=False, description="The viewer marks the meter critical while its value is below this (null: never from below)"
    )
    critical_above: StrictFloat | None = Field(
        allow_inf_nan=False, description="The viewer marks the meter critical while its value is above this (null: never from above)"
    )


class AffordancePresentation(BaseModel):
    """How one affordance is shown. Keyed by affordance name in `PresentationConfig.affordances`."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, description="Display label")
    icon: str = Field(min_length=1, description="Glyph rendered for the affordance")
    color: DeclaredColour = Field(description="CSS colour for the affordance's marker, or null: the one neutral marker colour")


class PresentationConfig(BaseModel):
    """The `presentation` declaration — pack-scope, observer-only, opt-in."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = Field(description="Config version")
    meters: dict[str, MeterPresentation] = Field(description="Per-meter presentation, keyed by meter name")
    affordances: dict[str, AffordancePresentation] = Field(description="Per-affordance presentation, keyed by affordance name")
