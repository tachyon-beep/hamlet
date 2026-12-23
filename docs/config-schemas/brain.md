# Brain configuration

`brain.yaml` declares the Q-network. [Learner configuration](learner.md) controls
how it trains. A brain declares its reward and three required network slots. Each slot has
a `type` and accepts only the fields for that type. There are no defaults.

```yaml
brain:
  reward: reward
  description: Flat Q-network
  encoder: {type: flat_mlp, hidden: [256, 128], activation: relu, dropout: 0.0, layer_norm: false}
  memory: {type: none}
  head: {type: q, hidden: []}
```

## Bind a reward

`reward` names the [drive](drive.md) used by this brain. The example binds
`drive.id: reward`. Set both names explicitly, including when the reward is
always zero. A level can replace a pack declaration, so compilation checks
the resulting pair for every level. Loading a compiled pack checks that
the binding and payment program still match their declarations.

The brain identity covers the selected name. Editing a payment formula
changes `drive_hash` even if the name and network stay the same. Changing
the name on both declarations also changes `brain_hash`. A learner can
then [transform](learner.md) the delivered amount for its training target.
Changing a reward leaves event predicates, stopping rules and reported
[measures](measures.md) under their own declarations.

## Encoder

`flat_mlp` reads the compact observation in compiled slot order. `hidden` is a
list of positive widths. Each hidden layer uses the declared
`activation` (`relu`, `gelu`, `swish`, `tanh` or `elu`), `dropout` in
`[0, 1)` and boolean `layer_norm`. Normalization precedes activation and
dropout follows it.

With `hidden: []` the memory or head reads the observation itself. Write
`encoder: {type: flat_mlp, hidden: []}`. The compiler refuses `activation`,
`dropout` and `layer_norm` here, even when they are `0.0` or `false`,
because no layer would use them. It requires all three when there are
hidden layers. The [`q` head](#head) follows the same rule.

With an [item selector catalog](groups.md#choose-what-the-brain-can-distinguish),
the flat network replaces each item row's index with one lane per catalog
entry. A present item sets one lane to 1. An absent row sets all to 0. Replay
stores the compact index. For `R` arena rows and `C` catalog entries, the
first layer reads `observation_dim + R × (C − 1)` inputs when `C > 0`.
An empty catalog leaves the input width unchanged. A flat network can associate
item slots with spawn order, even with interchangeable groups.

```yaml
encoder:
  type: token_set
  row_encoder: {mode: interaction_mlp, hidden_width: 32}
  token_embed_dim: 16
  aggregator: {type: attention, num_heads: 4}
  slot_identity: none
  item_join: members
```

`token_set` encodes rows with independent weights per compiled token type,
adds learned type embeddings and pools over present rows. Declare
`row_encoder: {mode: linear}` for one projection, or use `interaction_mlp`
with a positive `hidden_width` for a two-layer projection. The `mean`
aggregator takes no other fields. `attention` requires a positive `num_heads`
that divides `token_embed_dim`, then mean-pools attention outputs. Checkpoints
validate the token type schema for this encoder and the positional layout for
`flat_mlp`. Only `token_set` is eligible for cross-universe parameter transfer.

Larger token counts dilute each token's contribution to the mean. For a
`token_set` brain with `mean`, `uv run python -m townlet.universe check` reports
any type whose count exceeds `MEAN_CENSUS_ADVISORY` (64). This advice
leaves compilation and the exit status unchanged. Relative learning
performance has yet to be measured.

### Item join

Every `token_set` encoder declares `item_join`, even in an item-free pack.
A `flat_mlp` refuses the field. Use this setting to decide how an exposed
member such as durability reaches the item that owns it.

| Setting | What reaches the encoder |
| --- | --- |
| `coordinates` | Item and member tokens carry the item slot and the corresponding owner slot. Migrated packs use this setting. |
| `members` | The same tokens and coordinates, plus a contribution from each present member to its owner before pooling. |

For `members` the encoder projects each member with its descriptor and any
learned identity or traits, weights the result by the member value and sums
these contributions per item. Cyclic values contribute both components.
Absent rows contribute zero. With no exposed item members the encoder performs
the same computation under either setting. The choice still affects the
brain hash. To expose **which kind of item** the agent sees, choose the
[group's identity](groups.md#choose-what-the-brain-can-distinguish) separately.

[Observable effects](effects.md#subject_disclosure-required) carry an
authorised subject coordinate independently of `item_join`. An item effect
can match the item's `item_slot`. An affordance effect identifies the
compiled affordance row. A `flat_mlp` retains those fixed row positions.
An unordered set with `slot_identity: none` can lose the mapping between
an affordance's position in the layout and its identity. Use a positional
encoder when that mapping is essential, or give targets distinguishable
roles or learned identities and test the resulting behaviour. Mean pooling
of linear rows can erase which timer belonged to which subject.

For example, a battery and a capacitor can each expose `charge` with the
same scale, initial value and member traits. Give their observed groups
different roles in `groups.traits`. With `slot_identity: none` and
`item_join: members`, an `interaction_mlp` row encoder or an `attention`
aggregator can combine each charge with its owner's role in a single frame.
The compiler accepts the pair without requiring extra member traits.
Two otherwise identical gauges on the same battery still need a way to tell
them apart. The owner's role is the same for both.

In [the supervised measurements](../experiments/a44-encoder-join.md), the
member join met the readout target for trained slots on both tested brains.
Errors remained high for some slots absent during training. The study measures
readout accuracy. It leaves policy learning and generalization to new
placements open.

### Slot identity

`slot_identity` is required on every `token_set` encoder, and `flat_mlp` refuses it.

- **`none`** gives the encoder no learned identity per declaration. The
  compiler checks for twins using each token's published characteristics
  and traits. For item members it also considers the owning group's traits
  when the join can combine them with the value, as described above.
  With `interaction_mlp` or `attention`, a feedforward brain refuses
  twins with `[TOKEN-IDENTITY]`. A recurrent brain compiles them with
  the `history_only` warning. It needs history to distinguish them.
- **`learned`** adds one learned embedding per declared thing, not per slot index. The
  `self`, `affordance`, `variable_element` and `structure` slots are bound at compile time, and
  each reads the row of the declaration it stands for: a variable (or one element of a tensor
  variable), an affordance, an affordance-scope variable's row for one affordance, a blocked
  region or a fragment's position in the visible order. With
  [local disclosure](../architecture/STRATA.md#74-walls-and-the-structure-token)
  the same embedding can refer to a different wall on the next step.
  A particular item member shares its embedding across arena rows.
  A live `effect` or catalog-selected `item` uses its `context_index` to read the embedding
  for the corresponding catalog entry wherever it sits. A learned identity
  lets the compiler distinguish otherwise equal declarations in that table.
  Its effect on values depends on the encoder and aggregator.
  - An all-interchangeable item catalog supplies no item key. In a mixed catalog,
    interchangeable groups share `*`. A world currently contains a single agent.
  - Each table is sized from the compiled token spec and starts at zero. At
    initialization the network therefore equals the `none` network built from the same
    seed.

The table shows where an embedding enters the model. A value swap can
demonstrate that an encoder can distinguish two assignments. A particular
set of weights may still give both assignments the same output.

| `row_encoder` | `aggregator` | embedding enters | `learned` |
|---|---|---|---|
| `interaction_mlp` | `mean` or `attention` | after the first linear layer, ahead of its ReLU (`[capacity, hidden_width]`) | accepted |
| `linear` | `attention` | after the projection, ahead of attention (`[capacity, token_embed_dim]`) | accepted |
| `linear` | `mean` | once per present token, plus a value-weighted contribution for joined item members | refused at compile (`BRAIN-SLOT-IDENTITY-INERT`) on a level where every embedded token is always present |

**Linear rows with mean pooling.** Each token type with two or more slots
gets a `sums_only` stamp. The model averages all present rows. Under
`coordinates`, swapping two values between present rows of the same type
leaves their sum unchanged. With `members`, each item member's value also
weights its descriptor, owner slot and any learned member identity or traits.
Swapping values can then change the result. Item positions and group roles
still enter separately, so exchanging the positions of two items can leave
the result unchanged. The compiler still refuses twins whose presence can
vary. Choose `interaction_mlp` or `attention` to combine a joined value
with its item's position or role.

**Transfer.** An embedding row carries to another pack wherever its declaration has the same
identity there, including the group name for an observed item or affordance, variable id
(and element and owning group where applicable), effect id or blocked region.
A region matches when its complete set of cell coordinates matches, regardless of authoring order.
A transfer copies each target row from the source row of the same identity, leaves a row the
source lacks at the target's value (zero on a fresh network) and drops a row the target lacks, reporting the three per token type as
carried, cold and dropped; slot order and capacity do not matter. A table whose rows match one
for one is copied whole. Trait vectors carry by trait name. `strict_complete` refuses any cold or
dropped row or trait. The report also lists changes to the published carriers of each trait.
A membership change alone permits a strict transfer. A raw state load, which has no compiled identities, never carries a slot
table, and carries trait vectors by name. After a transfer the report's line reads, for example,
`Carried by id: energy, health. Cold: extra. Dropped: threat_level. Traits carried:
burned_by_moving. Cold: none. Dropped: lost_to_hazards. This matches ids and names
only, not what each pack declares under them.`

An id is a promise between packs. Two packs that both say `energy` and mean different things
transfer silently, and a carried row helps only as far as the token's other declared
parameters match: if the new pack's `fuel` runs 0 to 100 where the old one ran 0 to 1, the brain
meets a token it never trained on. The two values of `slot_identity` have different
`brain_hash`es, so a `none` brain and a `learned` brain never exchange weights.
The source and target also have to agree on `item_join`.

### Does my brain know which variable is which?

A variable token carries its value, declared parameters and
[traits](variables.md#traits). A learned embedding can identify its
declaration. Joined item members can also use the owning group's roles
[as described above](#item-join). The compiler checks for other twins among
deployed affordances on an aspatial substrate, exposed affordance members
and observable effects. An effect's signature includes scope, duration,
reapply policy and traits. Its commands are outside that signature.

| Your brain | What it knows | What you do |
|---|---|---|
| `flat_mlp` | Everything by position. | Nothing. It cannot be moved to another pack, and it does not read traits. |
| `token_set`, `slot_identity: none` | A binding encoder can distinguish published parameters and traits, including the group roles of joined members. | Use it when those differences suffice. Feedforward binding encoders refuse twins. Recurrent ones receive a `history_only` stamp. |
| `token_set`, `slot_identity: learned` | Each published variable, affordance, effect, item catalog entry and blocked region gets an embedding. | Use it when two things are alike on paper and different in your rules. The embeddings move to another pack wherever the thing has the same id. |
| `token_set` with traits | Each trait is a learned vector shared by everything that carries it. | Use them when a role recurs under different names between packs, or several things play one role. |
| A `linear` row encoder with a `mean` aggregator | Totals, token presence and any value-weighted item member projections. | Use it as a baseline. Read the `sums_only` warnings for its limits. |

A ship with two gauges, `fuel` and `hull`, both 0 to 1 and both starting full. Moving burns
fuel; hazard cells damage the hull. Under `none` the compiler refuses the pair, because the
brain would see "one gauge at 0.2, one at 0.9" and not which. Do not start one of them at 0.9
to get past this: that changes your world, and `uv run python -m townlet.universe check` reports the
pair as near-twins. Declare `slot_identity: learned`.

Moving a trained brain to a second ship pack: its `fuel` embedding is carried to the new pack's
`fuel`. A gauge the new pack adds starts cold. A gauge you renamed starts cold. And the carry is
only as good as the match: if the new pack's `fuel` runs 0 to 100 where the old one ran 0 to 1,
the brain meets a token it never trained on. Transfer also checks that each value head means the
same thing in both packs: the same action, and the same reward. That means the level's drive
(`drive_hash`), its target transform and, where the drive pays a potential, the discount. A different day length
counts only where the drive depends on it. A curiosity change is [reported](#read-the-plan-before-installation) and
does not block. A drive names terminals by id, so two
ships whose drives pay on differently named terminals (`hull_breached` in one, `breached` in the
other) are refused with `reward_mismatch`. Name them alike.

**Traits.** The second ship has `fuel`, `reserve_fuel` and `armor`. Name the roles once at the
root of `groups`, each with the variable members that play it.

```yaml
member_traits:
  burned_by_moving: ["agent:fuel", "agent:reserve_fuel"]
  lost_to_hazards: ["agent:armor"]
```

The first ship has only `agent:fuel` in the first role and `agent:hull` in
the second. Each trait's vector is
carried by name. What a shared trait does, in a supervised probe made while designing this (not
reproduced in this repository, and not measured under reinforcement learning): a brain trained on
the first ship reads the second ship's roles correctly up to one constant offset before any
training there, and on one of two brain shapes it then trains faster. It does not make
the second pack work untrained, and whether the offset changes which action the agent picks has
not been measured. A trait on the wrong thing is worse than no trait. Traits help only as far as
the other declared parameters match.

The second ship's `fuel` and `reserve_fuel` have equal parameters and traits
on the same agent. A feedforward binding encoder under `none` refuses them.
Declare `slot_identity: learned` to distinguish them while retaining the
shared trait. The packs
`configs/test/trait_roles_a` and `configs/test/trait_roles_b` are these two ships.

## Memory

`{type: none}` processes frames independently. It requires flat replay and
`learner.update.sequence_length: null`.

```yaml
memory: {type: lstm, hidden_size: 64, num_layers: 2, dropout: 0.1}
```

`lstm` requires sequential replay and a positive
`learner.update.sequence_length`. `hidden_size` and `num_layers` are
positive. Dropout is in `[0, 1)` and must be zero for a single layer. The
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
`hidden: []`, it is the only layer:

```yaml
head: {type: q, hidden: []}
```

The compiler then refuses the three settings, each at its own line, because
no layer would use them. With hidden layers it requires all three. To preserve
the behaviour of a pre-0.2.1 head with hidden layers, declare
`activation: relu`, `layer_norm: true` and `dropout: 0.0`. The
[migration tool](../../scripts/migration_0_2_1/README.md) removes the settings
from an older direct head. Retrain after migration. Resume and transfer check
the declared brain even when the weight shapes match.

```yaml
head:
  type: dueling_q
  value_stream: {hidden: [128], activation: relu}
  advantage_stream: {hidden: [128], activation: gelu}
  layer_norm: true
```

`dueling_q` combines a scalar value and per-action advantages as
`Q = V + (A - mean(A))`. Each stream declares a list of positive
`hidden` widths and its own activation. With `[]` the stream is linear. The head's `layer_norm` applies to
both streams' hidden layers independently of the encoder. Both settings are always required here.

All eight encoder, memory and head combinations are supported. A level's
`brain.yaml` replaces the entire pack brain. `brain_hash` tracks the selected
declaration without its description, and `pack_brain_hash` retains the pack
brain's identity. Use `inspect <pack> --level <level>` after compilation to see
the two hashes, encoder widths and source files together.

## Transfer a trainable policy inside Hamlet

A transfer uses a published donor to start a new learner in another
metrics database. Keep the checkpoint, SHA-256 sidecar, donor experiment,
metrics database and its run declaration together. If you already have a
recipient, use its own [resume path](run.md#checkpoints-and-recordings).

The donor can use any of the four replay types. Its replay stays behind and
its file does not change. A separate process
[reads the file as data](../../SECURITY.md#trust-boundaries). The digest does
not show who made it.

For example, run this Bash sequence at the repository root to train the
[token example](../../configs/test/token_transfer_a/) for 16 decisions on
CPU, inspect a fresh recipient at zero updates, then train it for one
episode.

```bash
export CUDA_VISIBLE_DEVICES=''
study=$(mktemp -d)
pack=configs/test/token_transfer_a
demo=(uv run python scripts/run_demo.py --config "$pack" --level L0_transfer --inference-port 0)
"${demo[@]}" --checkpoint-dir "$study/donor/models" \
  --metrics-db "$study/donor/metrics.db" --max-world-steps 16
donor=$(find "$study/donor/models" -name '*.pt')
recipient=(--checkpoint-dir "$study/new/models" --metrics-db "$study/new/metrics.db")
"${demo[@]}" "${recipient[@]}" --episodes 0 \
  --transfer-checkpoint "$donor" --source-db "$study/donor/metrics.db" \
  --source-config "$pack" --source-level L0_transfer \
  --state-policy fresh_target --parameter-policy strict_complete
"${demo[@]}" "${recipient[@]}" --episodes 1
```

The donor in this CPU example made two updates. All 30 online parameter
tensors initialised both recipient networks. The first episode ran for 61
decisions, made 13 updates and changed all 30 online tensors. The
[transfer test](../../tests/test_townlet/regressions/bac/test_transfer_cli.py)
checks exact continuation and unchanged donor state. These counts describe
this experiment and seed. Other declarations can change them.

### Read the plan before installation

Hamlet checks the source publication against its compiled donor, validates
the recipient and stages the copy. The log prints `Transfer plan before
installation` with a short list of the changed meanings: each field with its
value before and after, at most 20 of them and a count of the rest. Curiosity
settings and the day length come first. It says so
when nothing changed. A refusal prints the same list. A successful
installation records the whole plan under `report` in
`metrics.db.transfer.json` with schema `policy-transfer-v3`, and the log line
`Transfer report` gives the path of that file and repeats the list.
Keep that file for training resume. A recipient checkpoint records its
digest, so a changed or missing report stops recovery before the sinks
change. Standalone [evaluation](evaluation.md) can still identify the
transfer by digest without the donor or the report.

- `meaning_changes` names each changed field with its before and after
  values. Check the inputs, rights, visibility, bindings, actions, clocks,
  memory and learner before interpreting the reused weights. Two matching
  heads may request the same named item program while its commands or
  cooldown differ. Check `items.item_types`, `items_appearance`, effect
  visibility and the selected progress measure in the same report.
  An expression that calls one of the pack's [functions](functions.md) is
  shown as the calculation it stands for, so a changed function appears at
  every rule, condition, command, reward and variable that calls it, and
  renaming a function changes nothing. `movement` lists the steps that each
  action's `move` and `after_move` functions run. `$0` is the first argument.
- `meaning_changes` leaves out what no world depends on: the experiment's
  name, wording and presentation, `run`, the evaluation declarations, measures
  other than the progress measure and the `candidate` rule.
- `curiosity_changes` repeats the changed [curiosity](learner.md#curiosity)
  settings from that list. They never block a transfer, whichever kinds the two
  levels use.
- `inherits_novelty` is true when the donor's settings could pay it for novelty.
  The log then says that the inherited scores include past novelty payments,
  so expect them to be too high at first where the new run pays less. It
  describes the donor's own level, not an earlier donor that it started from.
- `source` and `target` each give the level's `day_length`, the drive terms
  that depend on it in `clocked_terms`, and `pays_novelty`. A different day
  length is refused only if one of the two lists names a term. A term depends
  on it through `time_in_window`, called directly, in a named formula or in
  the terminal condition that the term names.
- `heads` compares the meaning of each action and its reward. The reward
  part covers the drive, the [target transform](learner.md#reward-transforms)
  and, where the drive pays a potential, the discount. A `reward_mismatch`
  means that one of these or the day length differs. The
  [movement functions](movement.md) attached to an action are part of its
  meaning, with every function they call. Doubling a move, freezing it or
  charging energy for it makes a different action. A fifth
  grid axis can replace `INTERACT` at index 8 with `DIM4_NEG`. Both
  parameter policies refuse this mismatch. Both also require compatible
  token schemas, brain declarations and head reward semantics.
- `strict_complete` requires all parameters to transfer. `partial` allows
  compatible overlap. In `parameters`, `loaded_parameters` lists exact
  copies, `dropped_parameters` lists exclusions from the donor and
  `cold_started_parameters` lists recipient tensors retaining initial
  values. For `keyed_parameters`, inspect `carried_keys`, `cold_keys` and
  `dropped_keys` for individual rows. Trait vectors follow trait names.
- `state` describes the recipient's own learning state. `fresh_target`
  resets replay, optimiser and predictor learning. `retain_compatible`
  keeps compatible local state at a settled boundary. Neither option
  imports the donor's learning history. A new run starts with its own
  seed, counters and training streams.

For a scale check, double the `energy` normalisation maximum from 1 to 2
in a separate recipient copy's `groups.yaml`. Keep `--source-config`
pointing at the original pack. The report shows
`observations.agent.energy.normalization.max` changing from 1 to 2.
Raw energy 1 now maps to 0.5. In a different copy, change only
`learner.algorithm.gamma` from 0.99 to 0. This eliminates future credit
from the target. This pack has no potential shaping, so both changes
permit deliberate complete transfer. Neither establishes that the same
weights will behave or learn the same way.
