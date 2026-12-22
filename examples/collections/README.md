# Carry a lunchbox or watch it remotely

The agent and one full lunchbox start on the left of a two-cell grid.
Eating adds one energy per tick for three ticks. Choose whether the agent
can carry the box or check its contents remotely. Both options are ordinary
YAML. Nothing loads this directory at runtime.

The item group in `groups.yaml` has `fragment_order: {groups: 10}`.
The agent group in each `meal.yaml` has position 20, so the same bindings
survive a file rename. When combining both groups into one list, preserve
that order and remove the two [fragment positions](../../docs/config-schemas/declarations.md#identity-fragments-and-order).

## Try all three

After [setup](../../README.md#quick-start), run these commands from the
repository root in one shell. They leave the [original pack](../../configs/reference/lunchbox)
untouched.

```sh
work=$(mktemp -d)
cp -R configs/reference/lunchbox "$work/base"
cp -R examples/collections/base/. "$work/base/"
for variant in inventory watchlist
do
  cp -R "$work/base" "$work/$variant"
  cp -R "examples/collections/$variant/." "$work/$variant/"
done
printf 'Editable packs in %s\n' "$work"

for pack in "$work/base" "$work/inventory" "$work/watchlist"
do
  .venv/bin/python -m townlet.universe validate "$pack"
  .venv/bin/python -m townlet.universe compile "$pack"
  .venv/bin/python -m townlet.universe check "$pack" --level L0 --ticks 10 --seed 2
done
```

Each pack validates and writes its compiled artifact under `.compiled/`.
With seed 2, our ten-tick samples all reported `final_energy=3.0`.
`UP`, `DOWN` and `INTERACT` stay unavailable on a single row without
affordances. The check samples actions. The [acceptance tests](../../tests/test_townlet/integration/test_collection_library.py)
exercise the following sequences directly.

| Pack | Actions in order | What to expect |
| --- | --- | --- |
| [Base](base/meal.yaml) | `RIGHT`, `LEFT`, `EAT` | Only the cell with a full box permits `EAT`. The agent has no collection. |
| [Inventory](inventory/meal.yaml) | `PACK`, `RIGHT`, `EAT`, `DROP` | The box travels with the agent. The empty box lands on the right. |
| [Watchlist](watchlist/meal.yaml) | `MARK`, `RIGHT`, `REPORT`, `LEFT`, `EAT`, `RIGHT`, `REPORT`, `FORGET` | The box stays on the left. Remote readings go from 1 to 0. Forgetting resets the reading to −1. |

Run two short CPU training episodes on the inventory pack. The viewer
backend requests a free local port. Outputs go under `$work/run`.

```sh
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_demo.py \
  --config "$work/inventory" --level L0 --episodes 2 --inference-port 0 \
  --checkpoint-dir "$work/run/checkpoints"
```

## Make it yours

Both options replace just `meal.yaml` and `levels/L0/actions.yaml`.
The first declares the agent, the collection and the programs. The second
enables the action names for this level. Both use `insert` to remember an
object and `discard` to forget it. Inventory adds `attach` and `place` for
movement. `projection` exposes the slot to the agent.

In `$work/inventory/meal.yaml`, replace every `satchel` with `kit`.
Change the `DROP` predicate to `where: 'item.servings == 0.0'` and recompile.
The agent must now eat before dropping the box.

```sh
.venv/bin/python -m townlet.universe compile "$work/inventory"
```

When adapting a recipe, match the item group and its members in
[groups.yaml](base/groups.yaml) to your objects. Set the grid, start cell
and item appearance separately in [level.yaml](base/levels/L0/level.yaml).
To remove the option, restore its two files and compile again. This
replaces your edits in those files.

```sh
cp examples/collections/base/meal.yaml "$work/inventory/"
cp examples/collections/base/levels/L0/actions.yaml "$work/inventory/levels/L0/"
.venv/bin/python -m townlet.universe compile "$work/inventory"
```

## Age only the contents of a collection

Start with the base and copy the inventory and ageing files in order.
The [appearance rule](ageing/levels/L0/level.yaml) puts three boxes in one
cell. The [satchel](ageing/meal.yaml) can hold two. Each box starts with
three ticks of freshness.

```sh
cp -R "$work/base" "$work/ageing"
cp -R examples/collections/inventory/. "$work/ageing/"
cp -R examples/collections/ageing/. "$work/ageing/"
.venv/bin/python -m townlet.universe check "$work/ageing" --level L0 --ticks 10 --seed 2
```

`PACK` starts or renews one [effect](ageing/groups.yaml) on the agent. Each
tick it iterates the current members, subtracts one from `item.freshness`
and removes an instance when that value reaches zero. Changing the number
of boxes requires no new action or effect.

| Action | First box | Second box | Third box |
| --- | --- | --- | --- |
| `PACK` | 2 | 3 | 3 |
| `PACK` | 1 | 2 | 3 |
| `DROP` | 1 on the ground | 1 | 3 |
| `WAIT` | 1 on the ground | removed | 3 |

The [two-world test](../../tests/test_townlet/integration/test_collection_library.py)
also leaves all three boxes untouched in a world whose agent only waits.
