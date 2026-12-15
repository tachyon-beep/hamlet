# Brain configuration

`brain.yaml` declares the Q-network. [Learner configuration](learner.md) controls
how it trains. A brain has a description and three required slots. Each slot has
a `type` and accepts only the fields for that type. There are no defaults.

```yaml
brain:
  description: Flat Q-network
  encoder: {type: flat_mlp, hidden: [256, 128], activation: relu, dropout: 0.0, layer_norm: false}
  memory: {type: none}
  head: {type: q, hidden: [], activation: relu, layer_norm: true, dropout: 0.0}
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
  declared parameters alias for every weight setting. On a brain that binds tokens
  (`interaction_mlp` or `attention`) without memory, the compiler refuses such
  declarations `[TOKEN-IDENTITY]` and names the second declaration (see
  [variables](variables.md)). With `memory: lstm` it compiles them, stamped
  `history_only`: the brain can tell them apart only from how they change over time.
- **`learned`** adds one learned embedding per declared thing, not per slot index. The
  `self`, `affordance`, `variable_element` and `structure` slots are bound at compile time, and
  each reads the row of the declaration it stands for: a variable (or one element of a tensor
  variable), an affordance, an affordance-scope variable's row for one affordance, a blocked
  region. The rows of one item-profile variable share one embedding whatever their owner slot
  (the owner slot is a payload lane). An `effect` slot is assigned at runtime and reads the row
  of the catalog entry its `context_index` lane names, so an effect is identified wherever it
  sits. The embedding enters at the token's first nonlinearity before pooling, so it combines
  with the token's content instead of adding a constant to the pool, and the compiler does not
  refuse `[TOKEN-IDENTITY]` for the types that have one.
  - `agent` and `item` slots are assigned at runtime and get no embedding: what an item is
    reaches the brain through its profile's exposed variables.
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
| `linear` | `mean` | as a constant per present token: it tells which slots are present, never which holds which value | refused at compile (`BRAIN-SLOT-IDENTITY-INERT`) on a level where every embedded token is always present |

The same limit holds under `none`. Swapping only the values of two differently declared static
slots of one type, with their descriptors left in place, never moves the pooled output of a
`linear` row encoder under `mean`: every value enters the pool additively. The other three
combinations can bind a value to its declaration. A `linear` × `mean` level therefore compiles
stamped `sums_only` for each token type with two or more slots, and twins on it are refused only
where their presence varies; the refusal names `learned` (which tells which twin is present)
together with `interaction_mlp` or `attention` (which tells which holds which value).

**Transfer.** An embedding row carries to another pack wherever its declaration has the same
identity there: the same variable id (and element), affordance, effect id or blocked region.
A region matches when its complete set of cell coordinates matches, regardless of authoring order.
A transfer copies each target row from the source row of the same identity, leaves a row the
source lacks at the target's value (zero on a fresh network) and drops a row the target lacks, reporting the three per token type as
carried, cold and dropped; slot order and capacity do not matter. A table whose rows match one
for one is copied whole. Trait vectors carry by trait name. `strict_complete` refuses any cold or
dropped row or trait. A raw state load, which has no compiled identities, never carries a slot
table, and carries trait vectors by name. After a transfer the report's line reads, for example,
`Carried by id: energy, health. Cold: extra. Dropped: threat_level. Traits carried:
burned_by_moving. Cold: none. Dropped: lost_to_hazards. Carried identities assume the same
declared parameters in both packs.`

An id is a promise between packs. Two packs that both say `energy` and mean different things
transfer silently, and a carried row helps only as far as the token's other declared
parameters match: if the new pack's `fuel` runs 0 to 100 where the old one ran 0 to 1, the brain
meets a token it never trained on. The two values of `slot_identity` have different
`brain_hash`es, so a `none` brain and a `learned` brain never exchange weights.

### Does my brain know which variable is which?

A variable reaches a `token_set` brain as a token: its value, its declared parameters and its
[traits](variables.md#traits). Not its name, and not your rules. Two variables you declared alike
are the same token twice. The same holds for deployed affordances on an aspatial substrate (on a
spatial one, position tells them apart), the rows of an exposed affordance-scope variable, and
observable effects, whose tokens carry their scope, duration, reapply policy and traits but not
what their commands do.

| Your brain | What it knows | What you do |
|---|---|---|
| `flat_mlp` | Everything by position. | Nothing. It cannot be moved to another pack, and it does not read traits. |
| `token_set`, `slot_identity: none` | Only what you declared about each thing. Two things declared alike are refused on a feedforward brain. A recurrent brain compiles them, stamped `history_only`: it can tell which is which only from how they change. | Use it when your variables, affordances and effects really are told apart by their parameters or traits. Its weights move to any pack. |
| `token_set`, `slot_identity: learned` | Each variable, affordance, effect and blocked region also gets its own learned embedding. | Use it when two things are alike on paper and different in your rules. The embeddings move to another pack wherever the thing has the same id. |
| `token_set` with traits | Each trait is a learned vector shared by everything that carries it. | Use them when a role recurs under different names between packs, or several things play one role. |
| A `linear` row encoder with a `mean` aggregator | Totals, and which tokens are present. Never which token holds which value. | A baseline. Wherever a token type has two or more slots, `check` reports it and every record of the run is stamped `degraded`. Things declared alike compile where they are always present and are refused where their presence varies. |

A ship with two gauges, `fuel` and `hull`, both 0 to 1 and both starting full. Moving burns
fuel; hazard cells damage the hull. Under `none` the compiler refuses the pair, because the
brain would see "one gauge at 0.2, one at 0.9" and not which. Do not start one of them at 0.9
to get past this: that changes your world, and `python -m townlet.universe check` reports the
pair as near-twins. Declare `slot_identity: learned`.

Moving a trained brain to a second ship pack: its `fuel` embedding is carried to the new pack's
`fuel`. A gauge the new pack adds starts cold. A gauge you renamed starts cold. And the carry is
only as good as the match: if the new pack's `fuel` runs 0 to 100 where the old one ran 0 to 1,
the brain meets a token it never trained on. Transfer also checks that each value head means the
same thing in both packs: the same action, and the same reward, which is the level's drive
(`drive_hash`) together with its exploration's reward settings. A drive names terminals by id, so two
ships whose drives pay on differently named terminals (`hull_breached` in one, `breached` in the
other) are refused with `reward_mismatch`. Name them alike.

**Traits.** The second ship has `fuel`, `reserve_fuel` and `armor`. Name the roles once at the
root of `variables`, each with the things that play it:
`traits: {burned_by_moving: [fuel, reserve_fuel], lost_to_hazards: [armor]}`, where the first ship
wrote `traits: {burned_by_moving: [fuel], lost_to_hazards: [hull]}`. Each trait's vector is
carried by name. What a shared trait does, in a supervised probe made while designing this (not
reproduced in this repository, and not measured under reinforcement learning): a brain trained on
the first ship reads the second ship's roles correctly up to one constant offset before any
training there, and on one of two brain shapes it then trains faster. It does not make
the second pack work untrained, and whether the offset changes which action the agent picks has
not been measured. A trait on the wrong thing is worse than no trait. Traits help only as far as
the other declared parameters match.

Two things with the same parameters and the same traits are still twins: under `none` the second
ship's `fuel` and `reserve_fuel` are refused. Declare `slot_identity: learned` as well; the trait
is then what the two share and the embedding is what tells them apart. The packs
`configs/test/trait_roles_a` and `configs/test/trait_roles_b` are these two ships.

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

```yaml
head:
  type: q
  hidden: [128, 64]
  activation: gelu
  layer_norm: false
  dropout: 0.1
```

A `q` head declares a list of positive `hidden` widths and three settings for
every hidden layer. Each layer applies a linear projection, then LayerNorm if
`layer_norm` is true, then `activation` (`relu`, `gelu`, `swish`, `tanh` or
`elu`), then `dropout` in `[0, 1)`. These settings are independent of the
encoder. Dropout runs during training and `mc_dropout` evaluation.

The final linear projection emits one value per compiled action. With
`hidden: []`, it is the only layer. All three settings are still required and
contribute to `brain_hash`. To preserve the behaviour of a pre-0.2.1 pack,
declare `activation: relu`, `layer_norm: true` and `dropout: 0.0`. Retrain
after migration. Resume and transfer check the declared brain even when the
weight shapes match.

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
