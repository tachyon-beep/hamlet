# Townlet live viewer

A Vue 3 + Pinia + Vite app that watches Townlet agents act, step by step, in the browser. It
connects over WebSocket to a Townlet inference server and shows:

- which source it follows: training, checkpoint play, a fresh policy or a recording, with its run,
  level, world and decision;
- the world: a grid view on two-dimensional grids. Every other space has no map. There the decision
  panel gives the agent's position as numbers. The offers table does so for offers of any rank;
- the agent's meters, drawn from each variable's declared bounds and the pack's presentation, never
  from its name;
- each decision: the chosen action, signed Q-values, what was legal, the exploration rate, which
  offer it used and which open offers refused;
- every deployed offer, visited or not;
- the delivered reward, selected evaluation metric, elapsed ticks and interaction progress. On levels with a clock, the decision uses the declared day length. A 24-tick day shows hours. Other periods show the phase within the cycle;
- alerts, the decisions received and recent episode summaries with authored measures.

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
talks to, so open <http://127.0.0.1:5173>. Select **Connect** to follow the source the server offers. The page uses the same host for the viewer and inference.

## Connecting to the backend

The viewer connects to `ws://<page host>:8766/ws` (`wss://` when the page is served over HTTPS).
The port is fixed in `src/stores/simulation.js`; there is no proxy. If no server answers, the
viewer shows a connection error and retries every 3 seconds, up to 10 times.

A server that stops after its source has ended is not an error. The page says that the server has
stopped, keeps the last evidence on screen without its controls and waits for **Connect again**. If the
source was not complete, it also says that there may be decisions it never showed.

There are two ways to start a backend on port 8766. Run either from the repository root.

**While training.** `scripts/run_demo.py` trains and serves the latest checkpoint to the viewer.
The level's `run.identity.worlds` sets the number of training worlds. Pass
`--inference-port 8766` to match the viewer.

```bash
uv run scripts/run_demo.py --config configs/default_curriculum --level L0_0_minimal \
    --episodes 200 --inference-port 8766 --watch-world w0
```

`--watch-world w0` lets the page follow that world as it trains. Without it, the page can follow policy play and
recordings only. The first save appears after `run.envelope.checkpoint_interval` episodes and when the run ends. Until
then the page offers a fresh policy. Follow **Checkpoint play** once a save exists. The buttons beside the
speed load a newer save, or keep loading each new one.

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
returns to the world you followed before. Any backend above serves the recordings of a run trained with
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

## Protocol

The viewer speaks protocol `7.1.0` and refuses every other version. `src/stores/protocol.js` is the
one place that states the messages, their required fields and the commands. `src/stores/fixtures.js`
builds the same shapes for tests.

## Choose what to watch

The source panel names the evidence on screen. **Follow** takes a kind of source and one
of the worlds the server lists.
**Pause view** holds this page. Learning and other viewers continue. **Step one decision** advances a
paused view by exactly one decision. **Go** seeks to a decision within the available range. The
pause state and speed on screen are the ones the server reports for this page.

A new source clears the decisions, alerts, trail, gaps, totals and summaries of the old one. The
panel reports decisions the page missed and says when a view withholds readings.

The panel also says when a source has ended. **Complete** means no further decision will come, which
is always true of a recording. If the trainer stopped without saying how its work ended, the last
decisions keep their standing. The next launch settles whether that work is kept. Training can also go
on while its decisions are no longer recorded. The panel says so, and the standing of the decisions
already shown can still change.

Training discards an episode when it crashes, fails, is stopped or goes back to an earlier save. The
panel names each discarded episode, or each run of them, and says whether it is being played again.
This includes episodes discarded before you connected. A participant is not told the reason.

If a new save cannot be served, the page names it and gives the reason until a newer save loads. The
earlier policy plays on. A participant is not told the reason.

An operator also sees the practice stage each decision was collected in. It can change between batches.

In training a payment is provisional until the learner accepts its batch, then accepted, then
retained once a save holds it. A withdrawn attempt leaves the totals. Its decisions stay in the log,
marked. The totals come from the server. They sum the delivered payment of the followed world in its
current episode. Each decision counts once, in one standing.

## Read a decision

Open **Observations** for each value the agent received, by name. **Legal then** is what the agent
could choose. **Legal next** belongs to the following decision.
Q-values are signed score estimates. They are not probabilities or a measure of confidence. The
exploration rate is the chance that the choice was drawn at random from the legal actions.

An open offer can still refuse. The panel names each open offer that refused, its reason and the
offer finally used. A restricted view can withhold the reason. It says so. A recording does not
record refusals, and the panel says that too.

The offers table keeps five counts apart: ticks occupied, arrivals, interaction ticks,
interruptions and completions. A dash means the source supplied no reading. Zero means none.
A recording gives the same counts as live training did. A world without places has no ticks occupied or
arrivals, and a note under the table says so.
A participant who cannot observe every offer sees only those it has observed or used, with a note that
the full list is not supplied. Its **Observations** still list every value the policy received. A row about
something it has not observed carries a slot number instead of a name. The map says when walls and offers
are withheld.

**Possible causes** under a meter lists what the pack declares could change it, and the variables
each of them reads. It records nothing that happened.

Alerts and decisions are counted by decision, at any playback speed. The page keeps the latest
1,000 decisions. **Clear Log** empties the alert log and changes no reading or count.

## Read an episode

A frame shows the delivered amount and running total. The step ledger separates ordinary payment, curiosity,
shaping, the authored adjustment and rounding. Bars compare signed
magnitudes about zero within that ledger. Expand **Reward inputs** to
see which terms fired, the ledger each pays and the values and weights
they used. Novelty shows the provider reading, its base weight and runtime
scale, and the weight from the expression.

**Recent episodes** lists the newest ending first, including caps. Read
the declared perspective, direction, value and counts for each measure.
A neutral reading appears as unranked. A null aggregate appears as
**No sample**. The episode's ledger and events expand independently.
During replay the recorded result appears on its final frame. A participant's result has no measures
and no parts of the payment.
