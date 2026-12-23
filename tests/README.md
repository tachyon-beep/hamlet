# Townlet tests

The tests live in `tests/test_townlet/`. [CONTRIBUTING.md](../CONTRIBUTING.md#the-local-gate) lists
the checks to run before a pull request.

## Running tests

```bash
uv run pytest -n 4 --dist worksteal                    # the whole suite, in four processes
uv run pytest tests/test_townlet/unit/universe/        # one area
uv run pytest tests/test_townlet/unit/universe/ -x --no-cov   # stop at the first failure
uv run pytest -m perf --no-cov                         # the timing checks
```

A plain `uv run pytest` runs with `-m "not perf"`, so the wall-clock ratio checks are left out. It
also reports branch coverage, with no minimum.

## Markers

The markers are defined in `pyproject.toml`:

- `gpu`: needs CUDA. These tests are skipped when CUDA is unavailable.
- `integration`: integration tests.
- `e2e`: end-to-end tests.
- `perf`: wall-clock ratio asserts. Left out by default.

## Where a new test goes

| What you are testing | Directory under `tests/test_townlet/` |
|----------------------|---------------------------------------|
| One component on its own | `unit/`, then the component's folder |
| Several components working together | `integration/` |
| An invariant over random inputs (Hypothesis) | `properties/` |
| A defect that was fixed and must stay fixed | `regressions/` |
| Speed | `performance/` |

Other directories hold support code and data: `_fixtures/` (pytest fixtures), `utils/` and
`helpers/` (shared functions) and `fixtures/` (test data). `test_curriculum/` holds one older test
module. Put new curriculum tests in `unit/curriculum/`.

Test mechanics and contracts, not whether an agent learns a particular strategy.

## Fixtures

Fixtures are defined in the modules under `_fixtures/`. The `pytest_plugins` list in
`tests/test_townlet/conftest.py` loads them, so a test names a fixture as an argument without
importing it. Add a new fixture module to that list.

| Module | Fixtures |
|--------|----------|
| `config.py` | `test_config_pack_path`, `temp_config_pack`, `config_pack_factory`, `compile_universe` |
| `devices.py` | `device` (CUDA when available), `cpu_device` |
| `environment.py` | `basic_env`, `pomdp_env`, `temporal_env`, `multi_agent_env`, `env_factory`, `cpu_env_factory`, `custom_env_builder`, `grid2d_3x3_env`, `grid2d_8x8_env`, `aspatial_env`, `continuous1d_env`, `continuous3d_env` |
| `brain_configs.py` | `minimal_brain_config` |
| `training.py` | `replay_buffer`, `static_curriculum`, `epsilon_greedy_exploration`, `rnd_training_parent` |
| `temp.py` | `temp_test_dir`, `recording_output_dir` |
| `variable_meters.py` | `task001_config_4meter`, `task001_config_12meter`, `task001_env_4meter`, `task001_env_12meter` |

`basic_env`, `pomdp_env` and `temporal_env` hold one agent. `multi_agent_env` holds four
independent worlds. To build an environment from another pack, use `env_factory`:

```python
from tests.test_townlet.helpers.manual_episode import start_manual_episode


def test_two_worlds(env_factory):
    env = env_factory(num_agents=2)
    observations, _step = start_manual_episode(env)
    assert observations.shape == (2, env.observation_dim)
```

`env.reset()` needs an episode reservation, so tests that step an environment start it through
`helpers/manual_episode.py`.

`brain_configs.py` also has `flat_brain` and `token_brain`, plain functions that build a
`BrainConfig`.

## Builders and assertions

Import these from `tests.test_townlet.utils.builders`:

- `TestDimensions`: named sizes used by some tests.
- `make_grid2d_substrate`, `make_grid3d_substrate`: substrates built without a pack.
- `make_positions`: a position tensor.
- `make_vectorized_env_from_pack`: an environment built from a pack directory and a level name.
- `make_test_meters`, `make_test_episode_metadata`, `make_test_recorded_step`: recording data.

Import these from `tests.test_townlet.utils.assertions`: `assert_valid_observation`,
`assert_valid_action_mask`, `assert_meters_in_range`, `assert_positions_in_bounds`,
`assert_valid_rewards` and `assert_valid_dones`.
