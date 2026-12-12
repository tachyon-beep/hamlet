"""Which command kinds each command-list site admits: one table, read by every site.

A site is where an authored command list runs: an affordance interaction stage, an item
interaction or verb, an effect lifecycle hook, or a custom action. The compiler refuses a
command (nested ones included) whose kind its site does not admit, at the command's location.
No site keeps a subset of its own; a kind reaches a site by an entry here.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from townlet.effects.schema import CommandType

__all__ = ["ADMISSION", "CommandSite", "admits"]


class CommandSite(enum.Enum):
    """A kind of place an authored command list runs."""

    AFFORDANCE = "an affordance interaction"
    ITEM = "an item interaction"
    EFFECT = "an effect lifecycle hook"
    CUSTOM_ACTION = "a custom action"


#: (site, command kind) -> admitted. Every pair is listed, so a new site or kind is decided here.
ADMISSION: Final[Mapping[tuple[CommandSite, CommandType], bool]] = MappingProxyType(
    {(site, kind): True for site in CommandSite for kind in CommandType}
)


def admits(site: CommandSite, kind: CommandType) -> bool:
    """Whether ``site`` runs a command of ``kind``."""
    return ADMISSION[(site, kind)]
