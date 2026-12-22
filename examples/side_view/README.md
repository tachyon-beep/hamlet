# Fall and glide

A world seen from the side. The agent starts in the sky, and the nest is on
the floor to its right. Waiting drops it like a stone. Moving sideways gives
it lift, so it falls more slowly. Everything about falling is ordinary YAML
in [physics.yaml](physics.yaml).

After [setup](../../README.md#quick-start), work on a copy.

```sh
work=$(mktemp -d)
cp -R examples/side_view/. "$work"
.venv/bin/python -m townlet.universe validate "$work"
.venv/bin/python -m townlet.universe check "$work" --level L0 --ticks 40 --seed 2
```

`validate` warns that nothing lets the agent climb. That is true here.

## What happens on a tick

The [`movement`](../../docs/config-schemas/movement.md) declaration attaches
two [functions](../../docs/config-schemas/functions.md) to every command.

1. `glide` takes the move the agent asked for. It records that move, works out
   the new fall speed and returns the move that really happens.
2. Hamlet moves the agent and stops it at the floor.
3. `land` compares the distance decided with the distance travelled. If the
   agent fell short, it has landed, so its fall speed returns to 0.

An agent that only waits is at rows 1, 3 and 6. On the fourth tick it would
fall 4 more rows, but the floor is one row away. It lands on row 7.

## Change one thing

| Try this | Edit in `physics.yaml` | Result |
| --- | --- | --- |
| Weaker gravity | `gravity`: `initial_value: 2.0` | A slower fall |
| No lift | `lift`: `initial_value: 0.0` | Moving sideways falls as fast as waiting |
| Your own drag | In `with_drag`: `{return: "min(speed, 4.0)"}` | A top speed. Waiting gives rows 1, 3, 5 and 7. |
| No physics | `move: standard_move` and `after_move: null`, with the function below | The agent hangs in the air |

```yaml
- name: standard_move
  parameters: {move: vector}
  returns: vector
  writes: []
  body:
    - {return: "move"}
```

Speeds are in metres per second and one cell is one metre. `tick_seconds` is
the length of a tick, declared once. Change it and every formula follows.

The agent sees its position and `fall_speed`. It does not see `carry`, the part
of a cell left over from rounding, so two moments that look alike can fall by
a different number of rows. Add `agent` to `readable_by` and `exposed_to`, with a
`semantic_type` and a `normalization`, to show it.

This example shows the moving parts. We have not tuned it or trained an agent on it.
