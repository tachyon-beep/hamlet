"""Composed Q-networks and token encoders for townlet agents."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, cast, overload

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch.nn.attention import SDPBackend, sdpa_kernel

from townlet.agent.token_input import FlatItemSelector
from townlet.agent.token_input import TokenInputAssembler as _TokenInputAssembler
from townlet.config.brain_config import (
    Activation,
    BrainConfig,
    DirectFlatMLPConfig,
    DirectQHeadConfig,
    FlatMLPConfig,
    QHeadConfig,
    TokenSetConfig,
)
from townlet.universe.dto.token_spec import (
    PAYLOAD_SCHEMAS,
    VALUE_BLOCK_WIDTH,
    catalog_selected_types,
    identity_keys,
    identity_table_keys,
    normalized_slot,
    slot_key_rows,
)
from townlet.vfs.schema import VariableScope

if TYPE_CHECKING:
    from townlet.universe.dto.token_spec import TokenSpec


class _TokenTypeLayout(NamedTuple):
    """One live token type's compact slice and fixed network-boundary width."""

    type_name: str
    capacity: int
    payload_width: int
    compact_row_width: int
    start: int
    end: int


class _ItemMember(NamedTuple):
    """Contiguous rows of one exposed member in owner order."""

    start: int
    end: int
    cyclic: bool


_MEMBER_FEATURES = PAYLOAD_SCHEMAS["variable_element"]
_MEMBER_VALUE = 1 + _MEMBER_FEATURES.index("value_0")  # expanded rows start with presence


def _compile_item_members(spec: TokenSpec) -> tuple[_ItemMember, ...]:
    """Validate the compiled gather once. Slot indices are addresses only, never embedding keys."""
    variables = spec.get_type("variable_element")
    if variables is None:
        return ()
    indices = [b.slot_index for b in variables.slot_bindings if b.scope is VariableScope.ITEM]
    if not indices:
        return ()
    items = spec.get_type("item")
    if items is None or items.capacity == 0 or len(indices) % items.capacity:
        raise ValueError("Each exposed item member requires one row per item slot")
    keys = identity_keys(spec)["variable_element"]
    contexts = variables.slot_context_payloads
    owner = _MEMBER_FEATURES.index("owner_slot")
    width = _MEMBER_FEATURES.index("value_width_used")
    members = []
    for offset in range(0, len(indices), items.capacity):
        start = indices[offset]
        used = contexts[start][width] * VALUE_BLOCK_WIDTH
        if used not in (1, 2):
            raise ValueError("An item member needs a scalar or sine/cosine value")
        for slot, index in enumerate(indices[offset : offset + items.capacity]):
            if (
                index != start + slot
                or keys[index] != keys[start]
                or contexts[index][width] != contexts[start][width]
                or contexts[index][owner] != normalized_slot(slot, items.capacity)
            ):
                raise ValueError("Item member rows must be contiguous and ordered by owner slot")
        members.append(_ItemMember(start, start + items.capacity, used == 2))
    return tuple(members)


class TokenSetEncoder(nn.Module):
    """Permutation-invariant encoder over the compiled TokenSpec serialization.

    Consumes the flat token observation (`[batch, total_dims]`, rows in canonical
    type-then-slot order, presence leading each row) and reads it as a token set:

    1. per-type row encoders — linear projection or an explicitly selected
       ``Linear → ReLU → Linear`` interaction MLP before pooling, in an
       ``nn.ModuleDict`` keyed by token type NAME (a list indexed by roster position
       would re-bind weights silently on roster differences);
    2. a learned per-type embedding added post-projection (type-keyed, transfers); under
       ``slot_identity: learned`` also a learned per-static-slot embedding at the token's
       first nonlinearity before pooling (transfers row by declaration identity);
    3. all tokens pooled into ONE mixed set;
    4. the declared aggregator — ``mean`` (masked mean-pool) or ``attention``
       (explicit QKV + ``F.scaled_dot_product_attention`` per the unit-3 Global
       Constraints — deliberately NOT ``nn.MultiheadAttention``, whose fused path
       cannot be pinned for byte-exact training replay), then the same masked
       mean-pool;

    Masking is OUTPUT-SIDE (load-bearing): an absent token's zero row still
    embeds to the projection bias + type embedding, so its embedded row is multiplied
    by the bool presence mask AFTER encoding — exact-zero contribution AND exact-zero
    gradient for absent tokens, per aggregator type, pinned by test. Absent tokens are
    additionally excluded as attention KEYS; the all-empty unmask guard keeps softmax
    finite for a row with no present token (its pooled vector is forced to exact zero
    by the output-side mask + count clamp).

    Only types with capacity > 0 get an encoder: a structurally-absent type (capacity
    0 — e.g. `agent` in every shipped pack) contributes no parameters, so the
    ModuleDict key set IS the universe's live roster, which is what the cross-universe
    intersection load keys on. No LayerNorm/Linear ever sees the concatenated set
    width (Global Constraints); the token path is per-token-row only.
    """

    def __init__(self, token_spec: TokenSpec, config: TokenSetConfig) -> None:
        super().__init__()
        token_embed_dim = config.token_embed_dim
        row_encoder = config.row_encoder
        layouts: list[_TokenTypeLayout] = []
        compact_layout = token_spec.compact_layout()
        for token_type in token_spec.types:
            if token_type.capacity > 0:
                type_layout = compact_layout.get_type(token_type.type_name)
                assert type_layout is not None
                layouts.append(
                    _TokenTypeLayout(
                        type_name=token_type.type_name,
                        capacity=token_type.capacity,
                        payload_width=token_type.payload_width,
                        compact_row_width=type_layout.compact_row_width,
                        start=type_layout.start,
                        end=type_layout.end,
                    )
                )
        if not layouts:
            raise ValueError(
                "TokenSpec has no token type with capacity > 0; a token-set network over an " "empty roster cannot observe anything."
            )
        self._layouts: tuple[_TokenTypeLayout, ...] = tuple(layouts)
        self.obs_dim = token_spec.total_dims
        self.token_embed_dim = token_embed_dim
        self.input_assembler = _TokenInputAssembler(token_spec)
        self._item_members: tuple[_ItemMember, ...] = ()
        self._member_layout: _TokenTypeLayout | None = None
        if config.item_join == "members":
            self._item_members = _compile_item_members(token_spec)
            if self._item_members:
                self._member_layout = next(layout for layout in layouts if layout.type_name == "variable_element")

        # Keep linear modules and their creation order unchanged for retained state/RNG identity.
        if row_encoder.mode == "linear":
            self.encoders = nn.ModuleDict({layout.type_name: nn.Linear(layout.payload_width, token_embed_dim) for layout in self._layouts})
        else:
            hidden_width = row_encoder.hidden_width
            self.encoders = nn.ModuleDict(
                {
                    layout.type_name: nn.Sequential(
                        nn.Linear(layout.payload_width, hidden_width),
                        nn.ReLU(),
                        nn.Linear(hidden_width, token_embed_dim),
                    )
                    for layout in self._layouts
                }
            )
        # Learned per-type embedding, added post-projection. Zero-init: deterministic,
        # and the per-type projection weights already break type symmetry at step 0.
        self.type_embeddings = nn.ParameterDict({layout.type_name: nn.Parameter(torch.zeros(token_embed_dim)) for layout in self._layouts})
        # `slot_identity: learned`: one learned embedding per declared thing (identity key), not per
        # slot index: a static slot reads its key's row (`_slot_key_index_<type>`; the rows of one
        # item-profile variable share a key whatever their owner slot), and a catalog-selected
        # type's slot reads the row of the catalog entry its `context_index` lane selects. The
        # embedding is injected at the token's first nonlinearity before pooling, so it combines
        # with the token's content rather than adding a constant to the pool: inside an
        # interaction_mlp row encoder ahead of its ReLU ([keys, hidden_width]); after a linear
        # projection ahead of attention ([keys, token_embed_dim]). A linear row encoder under mean
        # has no such point: there it says only which tokens are present, and the compiler refuses
        # it on a level where no embedded slot's presence varies. Other dynamic slots are assigned
        # at runtime and get none. Zero-init draws no RNG, so every other parameter is seeded
        # exactly as under `none`; slot symmetry breaks through each slot's runtime content.
        # Under `none` nothing is registered: parameters, init RNG and forward are untouched.
        self.slot_embeddings: nn.ParameterDict | None = None
        self._slot_inside_row_encoder = row_encoder.mode == "interaction_mlp"
        # The width at the injection point: the interaction MLP's hidden layer, else the projection.
        match row_encoder.mode:
            case "interaction_mlp":
                slot_width = row_encoder.hidden_width
            case "linear":
                slot_width = token_embed_dim
        if config.slot_identity == "learned":
            table_keys = identity_table_keys(token_spec)
            self.slot_embeddings = nn.ParameterDict(
                {
                    layout.type_name: nn.Parameter(torch.zeros(len(table_keys[layout.type_name]), slot_width))
                    for layout in self._layouts
                    if layout.type_name in table_keys
                }
            )
            for type_name, rows in slot_key_rows(token_spec).items():
                self.register_buffer(f"_slot_key_index_{type_name}", torch.tensor(rows, dtype=torch.long), persistent=False)
        # Traits: one learned vector per (token type, trait), shared by every token of the type that
        # carries the trait; a token adds the sum of its traits' vectors at the same injection point
        # as a slot embedding, under `none` and `learned` alike. `_trait_member_<type>` is the 0/1
        # membership of each identity key (a slot, or an effect's catalog entry) in the type's traits.
        # Only traits a published token carries get a vector; the `trait_` prefix keeps a trait named
        # like a ParameterDict attribute (`items`, `type`) a legal key. Zero-init draws no RNG, and a
        # level whose tokens carry no trait registers nothing, so its parameters, init RNG and forward
        # are exactly those of a build without traits.
        self.trait_embeddings: nn.ModuleDict | None = None
        traited = [layout.type_name for layout in self._layouts if layout.type_name in token_spec.traits]
        if traited:
            self.trait_embeddings = nn.ModuleDict(
                {
                    type_name: nn.ParameterDict(
                        {f"trait_{name}": nn.Parameter(torch.zeros(slot_width)) for name in token_spec.traits[type_name].names}
                    )
                    for type_name in traited
                }
            )
            for type_name in traited:
                type_traits = token_spec.traits[type_name]
                member = torch.zeros(len(type_traits.rows), len(type_traits.names))
                for row, indices in enumerate(type_traits.rows):
                    member[row, list(indices)] = 1.0
                self.register_buffer(f"_trait_member_{type_name}", member, persistent=False)
        # The types whose rows select their identity row (table or traits) through a `context_index` lane.
        identified: set[str] = set()
        if self.slot_embeddings is not None:
            identified |= set(self.slot_embeddings)
        if self.trait_embeddings is not None:
            identified |= set(self.trait_embeddings)
        self._selected_tables: frozenset[str] = frozenset(catalog_selected_types(token_spec) & identified)

        self.aggregator_type = config.aggregator.type
        if config.aggregator.type == "attention":
            self.num_heads: int | None = config.aggregator.num_heads
            # Explicit QKV + output projection.
            self.q_proj: nn.Linear | None = nn.Linear(token_embed_dim, token_embed_dim)
            self.k_proj: nn.Linear | None = nn.Linear(token_embed_dim, token_embed_dim)
            self.v_proj: nn.Linear | None = nn.Linear(token_embed_dim, token_embed_dim)
            self.out_proj: nn.Linear | None = nn.Linear(token_embed_dim, token_embed_dim)
        else:
            self.num_heads = None
            self.q_proj = None
            self.k_proj = None
            self.v_proj = None
            self.out_proj = None

    @property
    def token_type_names(self) -> tuple[str, ...]:
        """The live roster this network was built for, in engine-canonical order."""
        return tuple(layout.type_name for layout in self._layouts)

    def _joined_members(self, rows: torch.Tensor) -> torch.Tensor:
        """Bind each value to its descriptor and optional identity before summing by item.

        A sum of affine projections alone loses which member supplied which value.
        The original member tokens and the two slot coordinates remain in the set.
        """
        project = self.encoders["variable_element"]
        if isinstance(project, nn.Sequential):
            project = project[0]
        identities = self._identity_rows("variable_element", None)
        total = None
        for start, end, cyclic in self._item_members:
            member = rows[:, start:end]
            projection = cast(torch.Tensor, project(member[:, :, 1:]))
            if identities is not None:
                projection = projection + identities[start:end]
            part = projection * member[:, :, _MEMBER_VALUE : _MEMBER_VALUE + 1]
            if cyclic:
                # The sine and cosine need different coefficients. At width one
                # rotation is the identity, so use a distinct bounded transform.
                if projection.shape[-1] > 1:
                    second = projection.roll(1, dims=-1)
                else:
                    second = projection.tanh()
                part = part + second * member[:, :, _MEMBER_VALUE + 1 : _MEMBER_VALUE + 2]
            part = part * (member[:, :, :1] > 0.5)
            if total is None:
                total = part
            else:
                total = total + part
        assert total is not None
        return total

    def _embed_tokens(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Slice the flat vector per type, embed, and concatenate the mixed set.

        Returns:
            tokens: [batch, N_total, token_embed_dim] embedded rows (unmasked)
            presence: [batch, N_total] bool presence mask
        """
        if obs.dim() != 2 or obs.shape[1] != self.obs_dim:
            raise ValueError(f"Expected observations with shape [batch, {self.obs_dim}], got {tuple(obs.shape)}")
        batch_size = obs.shape[0]
        embedded_parts: list[torch.Tensor] = []
        presence_parts: list[torch.Tensor] = []
        member_rows = joined = None
        if self._member_layout is not None:
            v = self._member_layout
            dynamic = obs[:, v.start : v.end].view(batch_size, v.capacity, v.compact_row_width)
            member_rows = self.input_assembler.expand_type(v.type_name, dynamic)
            joined = self._joined_members(member_rows)
        for layout in self._layouts:
            # `.view()` raises on copy (Global Constraints) — the flat slice of a
            # contiguous [batch, obs_dim] tensor reshapes without one.
            dynamic_rows = obs[:, layout.start : layout.end].view(batch_size, layout.capacity, layout.compact_row_width)
            if member_rows is not None and layout.type_name == "variable_element":
                rows = member_rows
            else:
                rows = self.input_assembler.expand_type(layout.type_name, dynamic_rows)
            presence_parts.append(rows[:, :, 0] > 0.5)
            selector = None
            if layout.type_name in self._selected_tables:
                selector = self.input_assembler.context_indices(layout.type_name, dynamic_rows)
            embedded = self._encode_rows(layout.type_name, rows[:, :, 1:], selector, joined) + self.type_embeddings[layout.type_name]
            embedded_parts.append(embedded)
            del rows
        return torch.cat(embedded_parts, dim=1), torch.cat(presence_parts, dim=1)

    def presence(self, obs: torch.Tensor) -> torch.Tensor:
        """The bool presence mask [batch, N_total] of the mixed token set, without encoding."""
        batch_size = obs.shape[0]
        parts = []
        for layout in self._layouts:
            dynamic_rows = obs[:, layout.start : layout.end].view(batch_size, layout.capacity, layout.compact_row_width)
            parts.append(self.input_assembler.expand_type(layout.type_name, dynamic_rows)[:, :, 0] > 0.5)
        return torch.cat(parts, dim=1)

    def _encode_rows(
        self, type_name: str, payload: torch.Tensor, selector: torch.Tensor | None, joined: torch.Tensor | None
    ) -> torch.Tensor:
        """Project one type's rows, injecting each row's identity embedding where it binds to content.

        ``selector`` is the catalog entry each row of a catalog-selected type names ([batch,
        capacity]); a static type's rows read their keys' rows instead."""
        encoder = self.encoders[type_name]
        slots = self._identity_rows(type_name, selector)
        if type_name == "item" and joined is not None:
            if slots is None:
                slots = joined
            else:
                slots = slots + joined
        if slots is None:
            return cast(torch.Tensor, encoder(payload))
        if self._slot_inside_row_encoder:
            first, activation, last = cast(nn.Sequential, encoder)
            return cast(torch.Tensor, last(activation(first(payload) + slots)))
        return cast(torch.Tensor, encoder(payload)) + slots

    def _identity_rows(self, type_name: str, selector: torch.Tensor | None) -> torch.Tensor | None:
        """What each row of a type adds at the injection point: its learned slot embedding and the
        sum of its traits' vectors, or None when the type has neither."""
        parts: list[torch.Tensor] = []
        if self.slot_embeddings is not None and type_name in self.slot_embeddings:
            table: torch.Tensor = self.slot_embeddings[type_name]
            if selector is not None:
                parts.append(table[selector])
            else:
                parts.append(table[cast(torch.Tensor, getattr(self, f"_slot_key_index_{type_name}"))])
        if self.trait_embeddings is not None and type_name in self.trait_embeddings:
            vectors = torch.stack(list(cast(nn.ParameterDict, self.trait_embeddings[type_name]).values()))
            member = cast(torch.Tensor, getattr(self, f"_trait_member_{type_name}"))
            if selector is not None:
                member = member[selector]
            parts.append(member @ vectors)
        if not parts:
            return None
        total = parts[0]
        for part in parts[1:]:
            total = total + part
        return total

    def pooled_embedding(self, obs: torch.Tensor) -> torch.Tensor:
        """The permutation-invariant pooled set embedding, [batch, token_embed_dim].

        Exposed separately from :meth:`forward` for the training-dynamical
        diagnostics (pooled-embedding norm, online-vs-target cosine drift).
        """
        tokens, presence = self._embed_tokens(obs)
        if self.aggregator_type == "attention":
            assert self.q_proj is not None and self.k_proj is not None and self.v_proj is not None and self.out_proj is not None
            assert self.num_heads is not None
            batch_size, n_tokens, _ = tokens.shape
            head_dim = self.token_embed_dim // self.num_heads
            # A row with no present token would mask every key and make softmax NaN;
            # unmask its keys and rely on the output-side zeroing below, which already
            # forces all-empty sets to an exact-zero pooled vector.
            all_empty = ~presence.any(dim=1, keepdim=True)
            key_mask = presence | all_empty
            query = self.q_proj(tokens).view(batch_size, n_tokens, self.num_heads, head_dim).transpose(1, 2)
            key = self.k_proj(tokens).view(batch_size, n_tokens, self.num_heads, head_dim).transpose(1, 2)
            value = self.v_proj(tokens).view(batch_size, n_tokens, self.num_heads, head_dim).transpose(1, 2)
            # Bool attn_mask: True = may attend. Broadcasts over heads and queries.
            # MATH backend pinned for byte-exact replay from the token
            # path (the reason for explicit QKV over nn.MultiheadAttention); fused
            # backends may vary bitwise across runs/devices (task-9 review I2).
            with sdpa_kernel([SDPBackend.MATH]):
                attended = F.scaled_dot_product_attention(query, key, value, attn_mask=key_mask[:, None, None, :])
            tokens = self.out_proj(attended.transpose(1, 2).reshape(batch_size, n_tokens, self.token_embed_dim))
        # Output-side masking: exact-zero contribution AND exact-zero gradient for
        # absent tokens — the multiply-by-zero cuts the autograd path.
        tokens = tokens * presence.unsqueeze(-1).to(dtype=tokens.dtype)
        counts = presence.sum(dim=1).clamp(min=1).to(dtype=tokens.dtype)
        return tokens.sum(dim=1) / counts.unsqueeze(-1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observations into pooled token embeddings."""
        return self.pooled_embedding(obs)


def _activation(activation: Activation) -> nn.Module:
    factories: dict[Activation, type[nn.Module]] = {"relu": nn.ReLU, "gelu": nn.GELU, "swish": nn.SiLU, "tanh": nn.Tanh, "elu": nn.ELU}
    return factories[activation]()


class PolicyDropout(nn.Dropout):
    """Use native dropout for training and a world-keyed mask for served decisions.

    The viewer binds masks only around its synchronous action selection. A single
    recurrent module receives a separate slice for each inter-layer boundary.
    """

    def __init__(self, p: float, *, site: str, width: int, calls: int) -> None:
        super().__init__(p)
        self.site = site
        self.width = width
        self.calls = calls
        self.selection_masks: torch.Tensor | None = None

    def forward(self, input: torch.Tensor, *boundary: int) -> torch.Tensor:
        if self.selection_masks is None or not self.training:
            return super().forward(input)
        # Each served decision has exactly one frame per world. Encoder frames
        # are flat [N, D] while recurrent memory and its head see [N, 1, D].
        mask = self.selection_masks
        if boundary:
            (index,) = boundary
            mask = mask[:, index]
        if input.shape[0] != mask.shape[0] or input.shape[-1] != self.width:
            raise RuntimeError("Policy dropout input disagrees with the bound world rows and layer width")
        return input * mask.reshape_as(input) / (1.0 - self.p)


def _hidden_layers(
    in_features: int, hidden: list[int], *, slot: str, activation: Activation, layer_norm: bool, dropout: float
) -> tuple[list[nn.Module], int]:
    layers: list[nn.Module] = []
    for index, width in enumerate(hidden):
        layers.append(nn.Linear(in_features, width))
        if layer_norm:
            layers.append(nn.LayerNorm(width))
        layers.append(_activation(activation))
        if dropout > 0.0:
            layers.append(PolicyDropout(dropout, site=f"{slot}/{index}", width=width, calls=1))
        in_features = width
    return layers, in_features


def _declared_layers(
    in_features: int, stack: FlatMLPConfig | DirectFlatMLPConfig | QHeadConfig | DirectQHeadConfig, *, slot: str
) -> tuple[list[nn.Module], int]:
    """A stack without hidden layers adds no module and draws nothing."""
    if isinstance(stack, DirectFlatMLPConfig | DirectQHeadConfig):
        return [], in_features
    return _hidden_layers(
        in_features, stack.hidden, slot=slot, activation=stack.activation, layer_norm=stack.layer_norm, dropout=stack.dropout
    )


class StackedLSTM(nn.Module):
    """``num_layers`` single-layer LSTMs with explicit dropout between layers.

    Same interface, initialisation order and semantics as ``nn.LSTM(num_layers=n,
    dropout=p, batch_first=True)``, except where the inter-layer dropout masks come from.
    A multi-layer cuDNN LSTM draws them from a private per-device state that is seeded once
    per process and then advances outside torch's generators and outside the checkpoint, so
    a resumed run would draw other masks than the uninterrupted one. Here each mask is an
    ordinary ``nn.Dropout`` draw from the generator the checkpoint carries.
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.layers = nn.ModuleList(
            nn.LSTM(input_size if index == 0 else hidden_size, hidden_size, batch_first=True) for index in range(num_layers)
        )
        self.inter_layer_dropout = PolicyDropout(dropout, site="memory", width=hidden_size, calls=num_layers - 1)

    def forward(self, inputs: torch.Tensor, hidden: HiddenState) -> tuple[torch.Tensor, HiddenState]:
        h_0, c_0 = hidden
        features = inputs
        h_n: list[torch.Tensor] = []
        c_n: list[torch.Tensor] = []
        for index, layer in enumerate(self.layers):
            if index > 0:
                features = self.inter_layer_dropout(features, index - 1)
            features, (h, c) = layer(features, (h_0[index : index + 1], c_0[index : index + 1]))
            h_n.append(h)
            c_n.append(c)
        return features, (torch.cat(h_n), torch.cat(c_n))


def _run_layers(features: torch.Tensor, layers: tuple[nn.Module, ...]) -> torch.Tensor:
    for layer in layers:
        features = layer(features)
    return features


HiddenState = tuple[torch.Tensor, torch.Tensor]


class QNetwork(nn.Module):
    """Encode a frame, optionally unroll memory, then evaluate each action."""

    def __init__(self, config: BrainConfig, *, obs_dim: int, action_dim: int, token_spec: TokenSpec | None) -> None:
        super().__init__()
        if action_dim <= 0:
            raise ValueError("action_dim must be positive")
        self.action_dim = action_dim
        self.obs_dim = obs_dim
        self._serving_rows: tuple[torch.Tensor, torch.Tensor] | None = None

        self.encoder: TokenSetEncoder | None = None
        encoder, head = config.encoder, config.head
        flat_layer_count = 0
        if encoder.type == "token_set":
            if token_spec is None or token_spec.total_dims != obs_dim:
                raise ValueError("brain.encoder.type=token_set requires a compiled TokenSpec matching obs_dim")
            self.encoder = TokenSetEncoder(token_spec, encoder)
            self._frame_layers: tuple[nn.Module, ...] = (self.encoder,)
            width = encoder.token_embed_dim
        else:
            flat_width = obs_dim
            item = None
            if token_spec is not None:
                item = token_spec.get_type("item")
            self.flat_selector: FlatItemSelector | None = None
            if token_spec is not None and item is not None and item.uses_catalog:
                if token_spec.total_dims != obs_dim:
                    raise ValueError("A flat item selector requires a compiled TokenSpec matching obs_dim")
                self.flat_selector = FlatItemSelector(token_spec)
                flat_width = self.flat_selector.width
            layers, width = _declared_layers(flat_width, encoder, slot="encoder")
            if head.type == "dueling_q":
                self.shared = nn.Sequential(*layers)
                self._frame_layers = (self.shared,)
            else:
                # Number the flat Q stack from input to output. The position of
                # its state keys is independent of where the memory is inserted.
                self._frame_layers = self._register_numbered_layers(layers, start=0)
                flat_layer_count = len(layers)
            if self.flat_selector is not None:
                self._frame_layers = (self.flat_selector, *self._frame_layers)

        memory = config.memory
        self.lstm: StackedLSTM | None = None
        if memory.type == "lstm":
            self.lstm = StackedLSTM(width, memory.hidden_size, memory.num_layers, memory.dropout)
            width = memory.hidden_size

        self.q_head: nn.Sequential | None = None
        self.value_stream: nn.Sequential | None = None
        self.advantage_stream: nn.Sequential | None = None
        self._q_layers: tuple[nn.Module, ...] = ()
        if head.type == "q":
            layers, out_width = _declared_layers(width, head, slot="head")
            layers.append(nn.Linear(out_width, action_dim))
            if encoder.type == "flat_mlp":
                self._q_layers = self._register_numbered_layers(layers, start=flat_layer_count)
            else:
                self.q_head = nn.Sequential(*layers)
                self._q_layers = (self.q_head,)
        else:
            value, advantage = head.value_stream, head.advantage_stream
            layers, out_width = _hidden_layers(
                width, value.hidden, slot="value", activation=value.activation, layer_norm=head.layer_norm, dropout=0.0
            )
            self.value_stream = nn.Sequential(*layers, nn.Linear(out_width, 1))
            layers, out_width = _hidden_layers(
                width, advantage.hidden, slot="advantage", activation=advantage.activation, layer_norm=head.layer_norm, dropout=0.0
            )
            self.advantage_stream = nn.Sequential(*layers, nn.Linear(out_width, action_dim))

    def telemetry_groups(self) -> tuple[tuple[str, tuple[nn.Parameter, ...]], ...]:
        """Name every parameter by brain slot, for gradient and weight norms.

        The slots ``Encoder``, ``Memory`` and ``Head`` partition the parameters. Finer groups
        follow the slot they refine: ``Encoder/<token type>`` (row encoder, type embedding and
        any slot embedding) and ``Encoder/Aggregator`` for a token-set encoder, and
        ``Head/Value`` and ``Head/Advantage`` for a dueling head.
        """

        def parameters(*modules: nn.Module | nn.Parameter | None) -> tuple[nn.Parameter, ...]:
            found: list[nn.Parameter] = []
            for module in modules:
                if isinstance(module, nn.Parameter):
                    found.append(module)
                elif module is not None:
                    found.extend(module.parameters())
            return tuple(found)

        groups: list[tuple[str, tuple[nn.Parameter, ...]]] = [("Encoder", parameters(*self._frame_layers))]
        if self.encoder is not None:
            encoder = self.encoder
            for type_name in encoder.token_type_names:
                slots = None
                if encoder.slot_embeddings is not None and type_name in encoder.slot_embeddings:
                    slots = encoder.slot_embeddings[type_name]
                traits = None
                if encoder.trait_embeddings is not None and type_name in encoder.trait_embeddings:
                    traits = encoder.trait_embeddings[type_name]
                groups.append(
                    (f"Encoder/{type_name}", parameters(encoder.encoders[type_name], encoder.type_embeddings[type_name], slots, traits))
                )
            if encoder.q_proj is not None:
                groups.append(("Encoder/Aggregator", parameters(encoder.q_proj, encoder.k_proj, encoder.v_proj, encoder.out_proj)))
        if self.lstm is not None:
            groups.append(("Memory", parameters(self.lstm)))
        if self.value_stream is not None:
            groups.append(("Head", parameters(self.value_stream, self.advantage_stream)))
            groups.append(("Head/Value", parameters(self.value_stream)))
            groups.append(("Head/Advantage", parameters(self.advantage_stream)))
        else:
            groups.append(("Head", parameters(*self._q_layers)))
        return tuple(groups)

    def _register_numbered_layers(self, layers: list[nn.Module], *, start: int) -> tuple[nn.Module, ...]:
        for index, layer in enumerate(layers, start=start):
            self.add_module(str(index), layer)
        return tuple(layers)

    @property
    def token_set_encoder(self) -> TokenSetEncoder:
        if self.encoder is None:
            raise ValueError("A token-set encoder is required")
        return self.encoder

    @property
    def token_type_names(self) -> tuple[str, ...]:
        return self.token_set_encoder.token_type_names

    def pooled_embedding(self, obs: torch.Tensor) -> torch.Tensor:
        return self.token_set_encoder.pooled_embedding(obs)

    def initial_hidden(self, batch_size: int, device: torch.device) -> HiddenState:
        if self.lstm is None:
            raise ValueError("Initial hidden state requires brain.memory.type=lstm")
        shape = (self.lstm.num_layers, batch_size, self.lstm.hidden_size)
        return torch.zeros(shape, device=device), torch.zeros(shape, device=device)

    def bind_serving_rows(self, world_ids: tuple[str, ...], device: torch.device) -> torch.Tensor | None:
        """Fix batched arithmetic order for a frozen policy, returning the mask permutation.

        A CPU linear kernel can give different last bits for the same dot product
        at different row offsets. Keep one vectorised pass and restore caller order
        before selecting actions or committing memory. Training keeps its own order.
        """
        order = sorted(range(len(world_ids)), key=world_ids.__getitem__)
        if order == list(range(len(world_ids))):
            self._serving_rows = None
            return None
        rows = torch.tensor(order, dtype=torch.long, device=device)
        self._serving_rows = rows, rows.argsort()
        return rows

    def _evaluate(self, features: torch.Tensor) -> torch.Tensor:
        if self.value_stream is None:
            return _run_layers(features, self._q_layers)
        assert self.advantage_stream is not None
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        return cast(torch.Tensor, value + (advantage - advantage.mean(dim=-1, keepdim=True)))

    @overload
    def forward(self, observations: torch.Tensor) -> torch.Tensor: ...

    @overload
    def forward(self, observations: torch.Tensor, hidden: HiddenState, /) -> tuple[torch.Tensor, HiddenState]: ...

    def forward(self, observations: torch.Tensor, *hidden: HiddenState) -> torch.Tensor | tuple[torch.Tensor, HiddenState]:
        rows = self._serving_rows
        if rows is not None:
            observations = observations.index_select(0, rows[0])
        if self.lstm is None:
            if hidden:
                raise ValueError("Hidden state is only accepted with brain.memory.type=lstm")
            scores = self._evaluate(_run_layers(observations, self._frame_layers))
            return scores if rows is None else scores.index_select(0, rows[1])
        if len(hidden) != 1:
            raise ValueError("brain.memory.type=lstm requires one (h, c) state")
        if observations.dim() != 3 or observations.shape[-1] != self.obs_dim:
            raise ValueError(
                f"Expected observations with shape [batch, sequence, observation] where observation={self.obs_dim}, "
                f"got {tuple(observations.shape)}"
            )
        batch, sequence, width = observations.shape
        encoded = _run_layers(observations.reshape(batch * sequence, width), self._frame_layers).reshape(batch, sequence, -1)
        h, c = hidden[0]
        if rows is not None:
            h, c = h.index_select(1, rows[0]), c.index_select(1, rows[0])
        features, (h, c) = self.lstm(encoded, (h, c))
        scores = self._evaluate(features)
        if rows is not None:
            scores, h, c = scores.index_select(0, rows[1]), h.index_select(1, rows[1]), c.index_select(1, rows[1])
        return scores, (h, c)
