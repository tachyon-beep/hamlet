"""The `traits` mapping a variables, effects or affordances declaration carries at its root."""

from __future__ import annotations

from typing import Annotated

from pydantic import AfterValidator

#: Trait name -> the entities of the declaring family that play it. Membership is a set, so each
#: list is held sorted: reordering a list changes no identity. The compiler checks the names
#: (identifiers), the lists (nonempty, no repeat) and every entity against the declarations.
TraitRoles = dict[str, Annotated[list[str], AfterValidator(sorted)]]
