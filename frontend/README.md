# Townlet live viewer

A Vue 3 + Pinia + Vite app that watches Townlet agents act, step by step, in the browser. It
connects over WebSocket to a Townlet inference server and shows:

- the world: a grid view of agent and affordance positions on spatial levels, or an aspatial
  view for levels without positions;
- the agent's meters, rendered from the metadata the server sends for the compiled universe
  (bounds, lethal limits, cascades) rather than from meter names;
- per-step and projected reward, time of day on temporal levels, and interaction progress;
- action and affordance usage, critical events and per-episode death certificates.

## Prerequisites

- Use Node.js 24.15 or later in the 24.x series. In `frontend/`, run
  `nvm install` and `nvm use` to select the version series in `.nvmrc`.
  The locked test dependencies, including jsdom, also support Node 22.22.2
  or later in the 22.x series and Node 26 or later.
- A running Townlet backend (see below).

## Run the viewer

```bash
cd frontend
npm ci
npm run dev
```

The dev server listens on port 5173 on loopback only (`vite.config.js`), like the backend it
talks to, so open <http://127.0.0.1:5173>. It connects to the host that served the page.

## Connecting to the backend

The viewer connects to `ws://<page host>:8766/ws` (`wss://` when the page is served over HTTPS).
The port is fixed in `src/stores/simulation.js`; there is no proxy. If no server answers, the
viewer shows a connection error and retries every 3 seconds, up to 10 times.

There are two ways to start a backend on port 8766. Run either from the repository root.

**While training.** `scripts/run_demo.py` trains and serves the latest checkpoint to the viewer.
The level's `run.identity.worlds` sets the number of training worlds. Pass
`--inference-port 8766` to match the viewer.

```bash
uv run scripts/run_demo.py --config configs/default_curriculum --level L0_0_minimal \
    --episodes 200 --inference-port 8766
```

**Replaying a saved run.** `townlet.demo.live_inference` serves a finished run's checkpoints
without training:

```bash
uv run python -m townlet.demo.live_inference \
    --checkpoint-dir runs/L0_0_minimal/<timestamp>/checkpoints \
    --source-db runs/L0_0_minimal/<timestamp>/metrics.db \
    --config configs/default_curriculum --level L0_0_minimal
```

`--port` defaults to 8766. `--step-delay` sets seconds between steps and defaults
to 0.2. The **Training checkpoint** bar shows completed episodes at that save
against the recorded launch limit. A full bar says nothing about how well the
agent plays. On a standalone viewer, `--episodes` sets the scale for display.
See [launch overrides](../docs/config-schemas/run.md#launch-overrides).

**Replaying recorded episodes.** The **Recordings** panel lists the served run's recorded episodes
(lane, episode, steps, reward), loads one, plays, pauses, steps or restarts it, and **Exit replay**
returns to live inference. Any backend above serves the recordings of a run trained with
`run.envelope.recording` enabled; the run's metrics database tells it where they are. See
[the replay guide](../docs/manual/REPLAY_USAGE.md).

## npm scripts

| Script | What it does |
|---|---|
| `npm run dev` | Start the Vite dev server with hot reload |
| `npm run build` | Build a production bundle into `dist/` |
| `npm run preview` | Serve the production build locally |
| `npm test` | Run the Vitest suite once (jsdom) |
| `npm run test:watch` | Run Vitest in watch mode |

There is no lint script.
