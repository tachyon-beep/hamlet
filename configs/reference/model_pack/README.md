# Townlet Reference Model Pack (runnable example)

The compiler identifies each declaration by its wrapper. This pack uses the following filenames.

- `experiment.yaml` names the experiment.
- `stratum.yaml` defines the world topology. `groups.yaml` declares the agent, items, affordances and their state.
- `actions.yaml` declares the action vocabulary.
- `brain.yaml` configures the brain.
- `variables.yaml` declares world variables. `items.yaml` declares object actions and programs. `effects.yaml` defines reusable effects.
- `evaluation.yaml` provides the pack's evaluation settings.
- `levels/L0_demo/` contains the level declarations.
  - `level.yaml` sets the vision mode, clock, episode limit, enabled affordances and enabled actions.
  - `arena.yaml` sets the geometry and placement.
  - `affordances.yaml`, `rules.yaml` and `terminals.yaml` specify interactions, state updates and episode endings.
  - `items.yaml` declares item appearance through `items_appearance:`.
  - `drive.yaml` and `learner.yaml` specify rewards and learning settings.
  - `run.yaml`, `measures.yaml` and `evaluation.yaml` specify training, measurement and held-out evaluation.

Validate the pack from the repository root.

```bash
uv run python -m townlet.universe validate configs/reference/model_pack
```
