"""Runtime effect catalog over lowered lifecycle programs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from townlet.config.effects_config import EffectScope
from townlet.effects.schema import CommandNode
from townlet.world.expression.ast_nodes import ASTNode

__all__ = ["CompiledEffect", "DurationProgram", "EffectCatalog"]


@dataclass(frozen=True)
class DurationProgram:
    """A lowered tick expression and the authored site used for domain errors."""

    ast: ASTNode
    site: str
    draw_site: str | None


@dataclass
class CompiledEffect:
    """Compiled effect with parsed and validated command pipelines."""

    id: str
    scope: str
    duration: int | str
    reapply_policy: str
    observable: bool
    subject_disclosure: Literal["hidden", "visible"] | None

    # Compiled command pipelines
    on_spawn: list[CommandNode]
    on_tick: list[CommandNode]
    on_despawn: list[CommandNode]
    on_interrupt: list[CommandNode]
    # Present only after lowering a string duration. Cache transport keeps the checked expression.
    duration_program: DurationProgram | None = None


@dataclass
class EffectCatalog:
    """Compiled effect catalog.

    Maps effect IDs to compiled effect definitions.
    """

    effects: dict[str, CompiledEffect]
    max_active_effects: dict[str, int] | None
    effect_name_to_id: dict[str, int] | None = None

    def __post_init__(self) -> None:
        scope_names = tuple(scope.value for scope in EffectScope)
        if self.effects and self.max_active_effects is None:
            raise ValueError("max_active_effects is required when EffectCatalog declares effects")
        if not self.effects and self.max_active_effects is not None:
            raise ValueError("max_active_effects must be None when EffectCatalog declares no effects")
        if self.max_active_effects is not None:
            missing = [scope for scope in scope_names if scope not in self.max_active_effects]
            unknown = [scope for scope in self.max_active_effects if scope not in scope_names]
            if missing or unknown:
                raise ValueError(f"max_active_effects must declare exactly {scope_names}; missing {missing}, unknown {unknown}")
            negative = {scope: count for scope, count in self.max_active_effects.items() if count < 0}
            if negative:
                raise ValueError(f"max_active_effects values must be >= 0; got {negative}")
            self.max_active_effects = dict(self.max_active_effects)

        # Build deterministic ID mapping for encoding effects in observations.
        ordered_ids = sorted(self.effects.keys())
        self.effect_name_to_id = {name: idx for idx, name in enumerate(ordered_ids)}

    def get(self, effect_id: str) -> CompiledEffect:
        """Get compiled effect by ID.

        Args:
            effect_id: Effect identifier

        Returns:
            Compiled effect

        Raises:
            KeyError: If effect ID not found
        """
        if effect_id not in self.effects:
            raise KeyError(f"Effect '{effect_id}' not found in catalog. Available effects: {list(self.effects.keys())}")
        return self.effects[effect_id]

    def __contains__(self, effect_id: str) -> bool:
        """Check if effect exists in catalog."""
        return effect_id in self.effects

    def __len__(self) -> int:
        """Number of effects in catalog."""
        return len(self.effects)

    def get_effect_index(self, effect_id: str) -> int:
        """Return deterministic integer ID for an effect, -1 if unknown."""
        if self.effect_name_to_id is None:
            return -1
        return self.effect_name_to_id.get(effect_id, -1)
