# Brain configuration

`brain.yaml` declares the Q-network. [Learner configuration](learner.md) controls
how it trains. A brain has a description and three required slots. Each slot has
a `type` and accepts only the fields for that type. There are no defaults.

```yaml
brain:
  description: Flat Q-network
  encoder: {type: flat_mlp, hidden: [256, 128], activation: relu, dropout: 0.0, layer_norm: false}
  memory: {type: none}
  head: {type: q, hidden: []}
```

## Encoder

`flat_mlp` reads the compact observation in compiled slot order. `hidden` is a
nonempty list of positive widths. Each hidden layer uses the declared
`activation` (`relu`, `gelu`, `swish`, `tanh` or `elu`), `dropout` in
`[0, 1)` and boolean `layer_norm`. Normalization precedes activation and
dropout follows it.

```yaml
encoder:
  type: token_set
  row_encoder: {mode: interaction_mlp, hidden_width: 32}
  token_embed_dim: 16
  aggregator: {type: attention, num_heads: 4}
```

`token_set` encodes rows with independent weights per compiled token type,
adds learned type embeddings and pools over present rows. Declare
`row_encoder: {mode: linear}` for one projection, or use `interaction_mlp`
with a positive `hidden_width` for a two-layer projection. The `mean`
aggregator takes no other fields. `attention` requires a positive `num_heads`
that divides `token_embed_dim`, then mean-pools attention outputs. The
compiler refuses declarations that would produce indistinguishable token
identities for this encoder, regardless of memory or head. Checkpoints
validate the token type schema for this encoder and the positional layout for
`flat_mlp`. Only `token_set` is eligible for cross-universe parameter transfer.

## Memory

`{type: none}` processes frames independently. It requires flat replay and
`learner.update.sequence_length: null`.

```yaml
memory: {type: lstm, hidden_size: 64, num_layers: 2, dropout: 0.1}
```

`lstm` requires sequential replay and a positive
`learner.update.sequence_length`. `hidden_size` is positive. `num_layers`
is 1–4. Dropout is in `[0, 1)` and must be zero for a single layer. The
memory reads the sequence of encoded frames and resets at episode boundaries.

## Head

`q` takes a list of positive `hidden` widths. Each hidden layer is a linear
projection followed by LayerNorm and ReLU. An empty list gives a single
output projection. Both forms emit one value per compiled action.

```yaml
head:
  type: dueling_q
  value_stream: {hidden: [128], activation: relu}
  advantage_stream: {hidden: [128], activation: gelu}
  layer_norm: true
```

`dueling_q` combines a scalar value and per-action advantages as
`Q = V + (A - mean(A))`. Each stream declares a nonempty list of positive
`hidden` widths and its own activation. The head's `layer_norm` applies to
both streams' hidden layers independently of the encoder.

All eight encoder, memory and head combinations are supported. A level's
`brain.yaml` replaces the entire pack brain. `brain_hash` tracks the selected
declaration without its description, and `pack_brain_hash` retains the pack
brain's identity.
