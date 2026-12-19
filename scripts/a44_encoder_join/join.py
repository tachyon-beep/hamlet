"""A44 M1 control and out-of-tree encoder joins."""

from __future__ import annotations

import torch
from torch import nn

from scripts.a44_encoder_join.rollout import LEVEL, member_blocks
from townlet.agent.network_factory import NetworkFactory
from townlet.agent.networks import TokenSetEncoder
from townlet.universe.dto.token_spec import PAYLOAD_SCHEMAS

ITEM_SLOT_FIXED = 1 + PAYLOAD_SCHEMAS["item"].index("item_slot")
VE_OWNER_FIXED = 1 + PAYLOAD_SCHEMAS["variable_element"].index("owner_slot")
VALUE_FIXED = 1 + PAYLOAD_SCHEMAS["variable_element"].index("value_0")
SLOT_LANES = ("published", "zeroed")
SET_BRAINS = ("imlp", "attn")


class EncoderJoinTokenSetEncoder(TokenSetEncoder):
    """Project present members at their item's row injection point.

    The shared and gated arms reuse the variable encoder. The older reset probe
    also ran an arm with its own zero-initialized projection.
    """

    def __init__(self, token_spec, config, *, blocks, variant, slot_lanes):
        super().__init__(token_spec, config)
        if variant not in ("own", "shared", "gated") or slot_lanes not in SLOT_LANES:
            raise ValueError("invalid join or slot treatment")
        self.icap = token_spec.get_type("item").capacity
        self.blocks = tuple(blocks)
        self.variant = variant
        self.slot_lanes = slot_lanes
        if variant == "own":
            source = self._variable_first()
            self.join_projection = nn.Linear(source.in_features, source.out_features, bias=False)
            nn.init.zeros_(self.join_projection.weight)

    def _variable_first(self):
        encoder = self.encoders["variable_element"]
        return encoder[0] if isinstance(encoder, nn.Sequential) else encoder

    def _expanded(self, type_name, dynamic_rows):
        rows = self.input_assembler.expand_type(type_name, dynamic_rows)
        if self.slot_lanes == "zeroed" and type_name in ("item", "variable_element"):
            rows = rows.clone()
            rows[:, :, ITEM_SLOT_FIXED if type_name == "item" else VE_OWNER_FIXED] = 0.0
        return rows

    def _joined(self, variable_rows):
        project = self.join_projection if self.variant == "own" else self._variable_first()
        identity = self._identity_rows("variable_element", None)
        total = None
        for start in self.blocks:
            rows = variable_rows[:, start : start + self.icap]
            part = project(rows[:, :, 1:])
            if identity is not None:
                part = part + identity[start : start + self.icap]
            if self.variant == "gated":
                # Bind each scalar to its declaration before summation.
                part = part * rows[:, :, VALUE_FIXED : VALUE_FIXED + 1]
            part = part * (rows[:, :, :1] > 0.5)
            total = part if total is None else total + part
        return total

    def _embed_tokens(self, obs):
        batch_size = obs.shape[0]
        dynamic, expanded = {}, {}
        for layout in self._layouts:
            name = layout.type_name
            dynamic[name] = obs[:, layout.start : layout.end].view(batch_size, layout.capacity, layout.compact_row_width)
            expanded[name] = self._expanded(name, dynamic[name])
        joined = self._joined(expanded["variable_element"])
        tokens, presence = [], []
        for layout in self._layouts:
            name = layout.type_name
            rows = expanded[name]
            presence.append(rows[:, :, 0] > 0.5)
            selector = self.input_assembler.context_indices(name, dynamic[name]) if name in self._selected_tables else None
            payload = rows[:, :, 1:]
            if name != "item":
                embedded = self._encode_rows(name, payload, selector, None)
            else:
                identity = self._identity_rows(name, selector)
                injected = joined if identity is None else joined + identity
                encoder = self.encoders[name]
                if self._slot_inside_row_encoder:
                    first, activation, last = encoder
                    embedded = last(activation(first(payload) + injected))
                else:
                    embedded = encoder(payload) + injected
            tokens.append(embedded + self.type_embeddings[name])
        return torch.cat(tokens, dim=1), torch.cat(presence, dim=1)


def build_model(universe, *, variant, slot_lanes, seed):
    """Start all three arms with exactly the same parameters, including the head."""
    level = universe.get_level(LEVEL)
    cfg, spec = level.brain, level.token_spec
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1000 + seed)
        model = NetworkFactory.build(cfg, obs_dim=spec.total_dims, action_dim=1, token_spec=spec)
        if variant == "stock" and slot_lanes == "published":
            return model
        if variant not in ("shared", "gated"):
            raise ValueError("the rollout probe requires parameter-matched arms")
        encoder = EncoderJoinTokenSetEncoder(
            spec,
            cfg.encoder,
            blocks=member_blocks(spec).values(),
            variant=variant,
            slot_lanes=slot_lanes,
        )
        encoder.load_state_dict(model.encoder.state_dict(), strict=True)
        model.encoder = encoder
        model._frame_layers = (encoder,)
    return model
