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
  slot_identity: none
```

`token_set` encodes rows with independent weights per compiled token type,
adds learned type embeddings and pools over present rows. Declare
`row_encoder: {mode: linear}` for one projection, or use `interaction_mlp`
with a positive `hidden_width` for a two-layer projection. The `mean`
aggregator takes no other fields. `attention` requires a positive `num_heads`
that divides `token_embed_dim`, then mean-pools attention outputs. Checkpoints
validate the token type schema for this encoder and the positional layout for
`flat_mlp`. Only `token_set` is eligible for cross-universe parameter transfer.

Which aggregator learns better is not measured. Mean pooling dilutes each token
as its type's count grows: when any type's compiled count exceeds `MEAN_CENSUS_ADVISORY` (`src/townlet/universe/dto/token_spec.py`), a
`token_set` brain with `mean` compiles with an advisory naming the counts.
`python -m townlet.universe inspect` prints it as `ADVISORY:`; it is not a refusal.

### Slot identity

`slot_identity` is required on every `token_set` encoder, and `flat_mlp` refuses it.

- **`none`** gives the encoder nothing per slot. Two tokens of one type with equal
  declared parameters alias for every weight setting. The compiler refuses such
  declarations `[TOKEN-IDENTITY]`, whatever the memory or head, and names the
  second declaration (see [variables](variables.md)).
- **`learned`** adds one learned embedding per static slot. The `self`, `meter`,
  `affordance` and `variable_element` slots are bound at compile time. The embedding
  enters at the token's first nonlinearity before pooling, so it combines with the
  slot's content instead of adding a constant to the pool. A static slot is then
  identifiable the way a `flat_mlp` identifies a slot by position, and the compiler
  does not refuse `[TOKEN-IDENTITY]` for static types.
  - Dynamic slots (`agent`, `item`, `effect`) are assigned at runtime and get no
    embedding. `[TOKEN-IDENTITY]` still refuses two identical observable effects under
    `learned`.
  - Each table is sized from the compiled token spec and starts at zero. At
    initialization the network therefore equals the `none` network built from the same
    seed.

Where the embedding enters depends on the row encoder and the aggregator. Swapping the
contents of two same-type static slots measures whether it can bind a slot to its
content: the pooled output must change under `learned` and stay unchanged under `none`.

| `row_encoder` | `aggregator` | embedding enters | `learned` |
|---|---|---|---|
| `interaction_mlp` | `mean` or `attention` | after the first linear layer, ahead of its ReLU (`[capacity, hidden_width]`) | accepted |
| `linear` | `attention` | after the projection, ahead of attention (`[capacity, token_embed_dim]`) | accepted |
| `linear` | `mean` | nowhere: each token stays affine in its content up to the mean, so an embedding is one constant that no swap changes | refused at compile, naming the two alternatives |

The same limit holds under `none`. Swapping only the values of two differently declared static
slots of one type, with their descriptors left in place, never moves the pooled output of a
`linear` row encoder under `mean`: every value enters the pool additively. The other three
combinations can bind a value to its declaration. On a `linear` × `mean` brain, the
`[TOKEN-IDENTITY]` refusal therefore names a declared difference between the twins, or
`learned` together with `interaction_mlp` or `attention`, never `learned` alone.

**The price of `learned`.** Slot embeddings transfer only between identical slot bindings
(equal `layout_hash`); per-type weights transfer across universes. In another universe a
slot index names a different declaration, so partial transfer cold-starts the target's
slot embeddings and discards the source's, reporting both. `strict_complete` transfer
refuses a checkpoint that carries them. A raw cross-universe state load never trusts them.
The two values have different `brain_hash`es, so a `none` brain and a `learned` brain never
exchange weights.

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
