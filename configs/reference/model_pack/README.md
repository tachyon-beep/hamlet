# Townlet Reference Model Pack (runnable example)

The compiler identifies each declaration by its wrapper. This pack uses the following filenames.

- `experiment.yaml` names the experiment.
- `stratum.yaml` and `environment.yaml` define the world topology and vocabulary.
- `actions.yaml` declares the action vocabulary.
- `brain.yaml` configures the brain.
- `variables.yaml`, `items.yaml` and `effects.yaml` declare the variables, item catalog and reusable effects.
- `levels/L0_demo/` contains the level declarations.
  - `level.yaml` sets the vision mode, clock, episode limit, enabled affordances and enabled actions.
  - `arena.yaml` sets the geometry and placement.
  - `affordances.yaml`, `rules.yaml` and `terminals.yaml` specify interactions, state updates and episode endings.
  - `items.yaml` declares item appearance through `items_appearance:`.
  - `drive.yaml` and `learner.yaml` specify rewards and learning settings.
  - `run.yaml` and `evaluation.yaml` specify the training run and held-out evaluation.

Validate the pack from the repository root.

```bash
uv run python -m townlet.universe validate configs/reference/model_pack
```
