"""Required reward binding, encoder, memory and Q-head declarations for a brain."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, model_validator

from townlet.config.drive_config import TERM_ID_PATTERN

Width = Annotated[StrictInt, Field(gt=0)]
Activation = Literal["relu", "gelu", "swish", "tanh", "elu"]


class _BrainDeclaration(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class FlatMLPConfig(_BrainDeclaration):
    type: Literal["flat_mlp"]
    hidden: list[Width] = Field(min_length=1)
    activation: Activation
    dropout: StrictFloat = Field(ge=0.0, lt=1.0)
    layer_norm: bool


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
    num_layers: StrictInt = Field(ge=1, le=4)
    dropout: StrictFloat = Field(ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def reject_inert_single_layer_dropout(self) -> LSTMConfig:
        if self.num_layers == 1 and self.dropout != 0.0:
            raise ValueError("lstm.dropout must be 0.0 when lstm.num_layers is 1")
        return self


class QHeadConfig(_BrainDeclaration):
    type: Literal["q"]
    hidden: list[Width]
    activation: Activation
    dropout: StrictFloat = Field(ge=0.0, lt=1.0)
    layer_norm: bool


class DuelingStreamConfig(_BrainDeclaration):
    hidden: list[Width] = Field(min_length=1)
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
    encoder: Annotated[FlatMLPConfig | TokenSetConfig, Field(discriminator="type")]
    memory: Annotated[NoMemoryConfig | LSTMConfig, Field(discriminator="type")]
    head: Annotated[QHeadConfig | DuelingQHeadConfig, Field(discriminator="type")]
