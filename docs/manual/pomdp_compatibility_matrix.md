# POMDP token-visibility reference

Townlet implements partial observability by filtering typed spatial tokens. It does not build a
grid raster or local window. A level with `active_vision: partial` keeps the compiled `TokenSpec`
and flat observation width unchanged, then passes its normalized `vision_range` to the
substrate's `visible()` method for every observation tick.

## Compatibility matrix

| Substrate | Partial visibility | Radius conversion | Relative-position payload |
| --- | --- | --- | --- |
| Grid2D | Supported | `max(1, ceil(vision_range * longest_axis / 2))` cells | `egocentric_delta()` divided by `max(axis_size - 1, 1)` |
| Grid3D | Supported | Same discrete formula | Same discrete normalization |
| GridND | Supported | Same discrete formula for any supported rank | Same discrete normalization on every axis |
| Continuous 1D–3D | Supported | `vision_range * longest_extent / 2` world units | `egocentric_delta()` divided by each axis extent |
| ContinuousND | Supported | Same continuous formula | Same continuous normalization on every axis |
| Aspatial | Pass-all | No radius; every entity is visible | Width-zero deltas |

Every spatial substrate combines per-axis deltas with its declared distance metric. `wrap`
uses the toroidal shortest path on that axis; clamp, bounce and sticky use ordinary in-bounds deltas.

Grid masks and wall capacity checks compare integer cell distances before
normalising positions. On an axis of length 100, a range of `0.14` gives
a radius of seven. With a Euclidean radius of 4,096 the offset (4096, 0)
is visible and (4096, 1) is outside. A compact float32 position can still
round two adjacent cells to the same reading on a very long axis.

## Configuration

Every substrate supports both vision modes. Aspatial worlds have no spatial
visibility filter.

`vision_range` is required with no default. A `partial` level supplies the normalized radius in
`[0, 1]`; a `global` level declares `vision_range: null`. A global level with a radius, or a
partial level with `null`, is refused at load with a message naming the fix.

The level selects partial visibility and supplies the required normalized range:

```yaml
level:
  progress_measure: null
  episode: {time_limit: 1000}
  enabled_affordances: []
  enabled_actions: {custom: []}
  active_vision: partial
  vision_range: 0.5
  active_temporal: false
  day_length: null
```

`progress_measure` names a [measure](../config-schemas/measures.md#measure-progress) or is `null`.

At runtime:

- Global visibility passes its declared `vision_range: null` to `visible()` as `None`, which
  admits every compiled entity slot that is otherwise present.
- Partial visibility passes `vision_range`. Publishers clear both presence and payload for each
  out-of-range spatial token.
- `egocentric_delta()` supplies bounded entity-minus-observer offsets using the same per-axis
  denominator as normalized absolute positions.
- The observer's `self` token remains present. Aspatial substrates expose no positional lanes.

## Check what each channel reveals

Every grid declares `structure_disclosure` and `max_structure_regions`.
Choose `local` to show only how visible walls connect within the radius.
Choose `whole_region` to identify visible pieces of the same wall even when
the connection is out of range. The [wall example](../architecture/STRATA.md#74-walls-and-the-structure-token)
shows how to size the local report.

A wall blocks movement and allows sight past it. An exposed distance
reading can locate an out-of-range target. A facing filter on a derived
reading can suppress that reading while the ordinary target row remains
visible. A condition on a legal action can also disclose information.
Review the [spatial disclosure warning](../compiler-diagnostics.md#spatial-disclosure)
in inspection and training preflight.

## Network choice

Partial visibility does not constrain the brain slots. Choose `memory.type: lstm` if
the policy needs to integrate information over time. This example uses token-set
encoding, but the LSTM also works with a flat encoder.

```yaml
brain:
  reward: reward  # the id of the drive this brain is paid by
  description: Token-set policy with LSTM memory
  encoder:
    type: token_set
    row_encoder: {mode: linear}
    token_embed_dim: 128
    aggregator: {type: attention, num_heads: 4}
    slot_identity: none
    item_join: members
  memory: {type: lstm, hidden_size: 128, num_layers: 1, dropout: 0.0}
  head: {type: q, hidden: [128], activation: relu, layer_norm: true, dropout: 0.0}
```

An LSTM requires sequential replay and a positive `learner.update.sequence_length`.
The encoder processes each frame before the LSTM reads the sequence. The head
produces Q-values for each output frame.

## Authoritative implementation surfaces

- Token schema and serialization: `src/townlet/universe/dto/token_spec.py`
- Token publishers: `src/townlet/environment/token_publishers.py`
- Substrate visibility contract: `src/townlet/substrate/base.py`
- Token-native networks: `src/townlet/agent/networks.py`
- Brain schema: `docs/config-schemas/brain.md`
- Stratum semantics: `docs/architecture/STRATA.md` §7
