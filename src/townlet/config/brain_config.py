"""Required reward binding, encoder, memory and Q-head declarations for a brain."""

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Discriminator, Field, StrictFloat, StrictInt, Tag, model_validator

from townlet.config.drive_config import TERM_ID_PATTERN

Width = Annotated[StrictInt, Field(gt=0)]
Activation = Literal["relu", "gelu", "swish", "tanh", "elu"]


class _BrainDeclaration(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


# Pydantic puts the chosen shape in an error's path. The spaces keep it apart from an authored key.
LAYERS = "hidden layers"
NO_LAYERS = "no hidden layers"
LAYER_SETTINGS = frozenset({"activation", "dropout", "layer_norm"})


def _stack_shape(value: Any) -> str:
    """Choose the shape to check a stack against, so that an author sees the refusals of one shape only.

    A list decides by itself. When ``hidden`` is missing or no list, a layer setting shows that layers were meant.
    """
    fields = value
    if not isinstance(value, Mapping):
        fields = vars(value)
    hidden = fields.get("hidden")
    if isinstance(hidden, list):
        layers = bool(hidden)
    else:
        layers = not LAYER_SETTINGS.isdisjoint(fields)
    return LAYERS if layers else NO_LAYERS


class FlatMLPConfig(_BrainDeclaration):
    """A flat encoder with hidden layers. Every layer uses the three settings."""

    type: Literal["flat_mlp"]
    hidden: list[Width] = Field(min_length=1)
    activation: Activation
    dropout: StrictFloat = Field(ge=0.0, lt=1.0)
    layer_norm: bool


class DirectFlatMLPConfig(_BrainDeclaration):
    """A flat encoder without hidden layers. The memory or head reads the observation itself."""

    type: Literal["flat_mlp"]
    hidden: list[Width] = Field(max_length=0)


FlatEncoderConfig = Annotated[
    Annotated[FlatMLPConfig, Tag(LAYERS)] | Annotated[DirectFlatMLPConfig, Tag(NO_LAYERS)], Discriminator(_stack_shape)
]


class MeanAggregatorConfig(_BrainDeclaration):
    type: Literal["mean"]


class AttentionAggregatorConfig(_BrainDeclaration):
    type: Literal["attention"]
    num_heads: Width


SetAggregatorConfig = Annotated[MeanAggregatorConfig | AttentionAggregatorConfig, Field(discriminator="type")]


class LinearRowEncoderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    mode: Literal["linear"]


class InteractionMLPRowEncoderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    mode: Literal["interaction_mlp"]
    hidden_width: Width


RowEncoderConfig = Annotated[LinearRowEncoderConfig | InteractionMLPRowEncoderConfig, Field(discriminator="mode")]


SlotIdentity = Literal["learned", "none"]


class TokenSetConfig(_BrainDeclaration):
    """Encode rows by compiled token type and pool without regard to row order.

    ``slot_identity`` is required. ``none`` gives the encoder nothing per slot: two tokens of one
    type with equal declared parameters alias. ``learned`` adds one learned embedding per static
    slot at the token's first nonlinearity before pooling (inside an ``interaction_mlp`` row
    encoder, ahead of its ReLU; after a ``linear`` row projection, ahead of ``attention``). What
    each brain can do with either, and what the compiler refuses, depends on the level (which
    tokens' presence varies), so the compiler decides it per level, not this declaration.

    Both ``item_join`` settings keep the published slot coordinates. ``members`` also
    combines exposed member values with their owner's row before pooling.
    """

    type: Literal["token_set"]
    row_encoder: RowEncoderConfig
    token_embed_dim: Width
    aggregator: SetAggregatorConfig
    slot_identity: SlotIdentity
    item_join: Literal["coordinates", "members"]

    @model_validator(mode="after")
    def validate_attention_geometry(self) -> TokenSetConfig:
        if self.aggregator.type == "attention" and self.token_embed_dim % self.aggregator.num_heads != 0:
            raise ValueError(
                f"token_embed_dim ({self.token_embed_dim}) must be divisible by aggregator.num_heads ({self.aggregator.num_heads})"
            )
        return self


class NoMemoryConfig(_BrainDeclaration):
    type: Literal["none"]


class LSTMConfig(_BrainDeclaration):
    type: Literal["lstm"]
    hidden_size: Width
    num_layers: StrictInt = Field(ge=1)
    dropout: StrictFloat = Field(ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def reject_inert_single_layer_dropout(self) -> LSTMConfig:
        if self.num_layers == 1 and self.dropout != 0.0:
            raise ValueError("lstm.dropout must be 0.0 when lstm.num_layers is 1")
        return self


class QHeadConfig(_BrainDeclaration):
    """A Q head with hidden layers. Every hidden layer uses the three settings."""

    type: Literal["q"]
    hidden: list[Width] = Field(min_length=1)
    activation: Activation
    dropout: StrictFloat = Field(ge=0.0, lt=1.0)
    layer_norm: bool


class DirectQHeadConfig(_BrainDeclaration):
    """A Q head without hidden layers. One linear projection gives each action its value."""

    type: Literal["q"]
    hidden: list[Width] = Field(max_length=0)


SingleQHeadConfig = Annotated[
    Annotated[QHeadConfig, Tag(LAYERS)] | Annotated[DirectQHeadConfig, Tag(NO_LAYERS)], Discriminator(_stack_shape)
]


class DuelingStreamConfig(_BrainDeclaration):
    hidden: list[Width]
    activation: Activation


class DuelingQHeadConfig(_BrainDeclaration):
    type: Literal["dueling_q"]
    value_stream: DuelingStreamConfig
    advantage_stream: DuelingStreamConfig
    layer_norm: bool


class BrainConfig(_BrainDeclaration):
    """The composed network. Training parameters belong to the learner."""

    reward: str = Field(pattern=TERM_ID_PATTERN)
    description: str = Field(json_schema_extra={"identity": False})
    encoder: Annotated[FlatEncoderConfig | TokenSetConfig, Field(discriminator="type")]
    memory: Annotated[NoMemoryConfig | LSTMConfig, Field(discriminator="type")]
    head: Annotated[SingleQHeadConfig | DuelingQHeadConfig, Field(discriminator="type")]
