# Packs

Each pack is a folder of YAML files that describes one experiment. To write your own, follow
[Write a pack](../docs/config-schemas/README.md). More packs to edit are in [examples/](../examples/).

## Start here

| Folder | What it is |
| --- | --- |
| [reference/](reference/README.md) | Small packs that each show a few mechanics, from one meter and one choice to an orbital foundry. Read these first. |
| [default_curriculum/](default_curriculum/) | The worked example: a survival world in five levels, from a 3 × 3 grid with one place to sleep to a day with opening hours. The [README](../README.md#train-an-agent-and-watch-it) trains its first level. |
| [simple/](simple/) | One level on an 8 × 8 grid with four places to visit. |

## Packs that try one feature

| Folder | What it is |
| --- | --- |
| [trial002_money_log_gdp/](trial002_money_log_gdp/README.md) | Money that rises and falls in a cycle, shown to the agent on a logarithmic scale. |
| [trial_k_cold/](trial_k_cold/) | A winter that lowers the agent's comfort, and a coat that reduces how much cold lands. |
| [L5_multi_agent/](L5_multi_agent/) | Three separate worlds with one agent in each. Despite the name, no world holds more than one agent. |

## Packs for testing Hamlet

The tests depend on these. They are poor starting points for your own work.

| Folder | What it is |
| --- | --- |
| [aspatial_test/](aspatial_test/) | A world with no map. |
| [static_epistemic_access/](static_epistemic_access/README.md) | A reward that reads a value the agent cannot see. |
| [test/](test/) | Small packs, each made for particular tests. Three of them must fail to compile: `vfs_circular_dependency`, `vfs_type_mismatch` and `vfs_undefined_var`. |
| [benchmarks/](benchmarks/l2_token_regression/README.md) | Brain and learner templates for a benchmark script. These are not packs. |

## Check a pack

```bash
uv run python -m townlet.universe validate configs/simple
```

`uv run python scripts/validate_compiler_cli.py` validates every pack in this folder.
