# Reference packs

Each of the six examples below runs at level `L0`. They use the standard
[declarations](../../docs/config-schemas/declarations.md), including explicit
learner, brain and evaluation settings in each pack's `machinery.yaml`.
Every pack also declares starting values for its
[execution limits](../../docs/config-schemas/effects.md#execution-limits).
The existing [model pack](model_pack/) uses `L0_demo`.

From the repository root, sample a pack or run the behavioral checks.

```bash
uv run python -m townlet.universe check configs/reference/zyjkl --level L0 --ticks 16 --seed 7
uv run pytest --no-cov -q tests/test_townlet/integration/test_run_comparison.py \
  tests/test_townlet/integration/test_reference_mechanics.py
```

The compiler validates all packs in CI. The tests use real training and
evaluation for Zyjkl and dispatch. For the remaining examples they choose
legal actions and read the resulting state. All mechanics live in YAML.

## One meter and one choice

[Zyjkl](zyjkl/world.yaml) has one agent, one meter, one legal action and
no spatial coordinates. Each PUSH adds one. At ten the `reached_ten`
terminal wins. The `reached` measure scores success and `ticks` counts live
transitions, including the last push. A time cap would score zero for
`reached`. With only one action, this checks the simulation and scoring.

[Dispatch A](dispatch_a/world.yaml) and [Dispatch B](dispatch_b/world.yaml)
introduce a choice. Do you ship one parcel or sort four? Both score the
fraction of episodes that end in shipment. [Train and compare the two
reward designs](../../docs/config-schemas/comparison.md).

## Mechanics catalogue

[The mechanics probe](https://github.com/tachyon-beep/hamlet/issues/109)
asks whether fixed sequences of existing operations can express common
mechanics. The [behavior tests](../../tests/test_townlet/integration/test_reference_mechanics.py)
check both the active behavior and the conditions that block it.

| Mechanic | Declaration | What happens |
| --- | --- | --- |
| Inventory and eating | [Lunchbox item](lunchbox/meal.yaml) | GET fills a real inventory slot. The held item's EAT command spends its one serving. Dropping and picking up the same box preserves the empty state. |
| Timed buff | [Nourished effect](lunchbox/meal.yaml) | The effect grants one energy on each of three ticks, beginning on the eating step. Its despawn hook clears the boost. |
| Cooldown | [HARVEST](workshop/mechanics.yaml) | The action records the current tick plus three. Its guard blocks the next two decisions even if branches are available. |
| Regrowth | [Regrow rule](workshop/mechanics.yaml) | Every second step grows one branch, up to the declared limit of two. |
| Wages | [Wage rule](workshop/mechanics.yaml) | Every third step pays two coins. The tick rules read the clock before it advances. |
| Shop | [BUY_BLANK](workshop/mechanics.yaml) | The buyer spends two coins for one blank. A balance check and a capacity check gate the purchase. |
| Crafting | [CRAFT_KEY](workshop/mechanics.yaml) | One action checks and spends one wood and one blank, then grants a key. |
| Key and door | [OPEN_DOOR](workshop/mechanics.yaml) | The action requires a key, consumes it and sets the flag that ends the episode. |

The lunchbox contains an item-scoped serving count. The inventory verb
remains selectable while the empty box is held. Its guard prevents another
benefit. Eating leaves the box in its slot until DROP. General held-item
queries and removing an item on consumption remain separate work
([#108](https://github.com/tachyon-beep/hamlet/issues/108)).
To make the meal less nourishing as it cools, copy the pack and replace
`duration: 3` on the `nourished` effect in `meal.yaml` with the following field.

```yaml
duration: "where(tick < 3, 3, 1)"
```

Use GET on tick 0, then EAT on tick 1 for three ticks of energy. If you wait
twice between the actions, eating on tick 3 gives just one tick. The runtime chooses
the [duration](../../docs/config-schemas/effects.md#duration) when the meal
is eaten. Crossing tick 3 afterward cannot shorten an existing boost.

The [workshop](workshop/world.yaml) represents materials, the key and
the door with bounded scalar counts and flags. It uses no item slots.
Opening the door is a terminal state change in an aspatial world. The
example makes no change to grid passability.

## One empire per galaxy

[Orbital foundry](orbital_foundry/world.yaml) runs four independent training
worlds with one shared policy. Each galaxy contains one empire and two
[planets](orbital_foundry/industry.yaml) with separate output values.
INTERACT mines two minerals on Ceres or four on Pallas. SMELT converts two
minerals to one alloy. BUILD spends two alloys on a station and reaches
the dominance terminal.

The `galaxy_alloys` reduction reads only the empire in that world. The
test sends one empire to Pallas to build, while the other three stay on
Ceres. Their minerals and episode endings stay independent. Rival empires
and Schoolyard await support for several agents in one world.
