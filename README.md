# Hamlet

Hamlet is **a language for building machine learning experiments without writing
code**. We're building a sandbox where you can invent a game, train an agent in
it and see what happens when you change one rule.

It's the last pickup of the day. Your dispatcher can ship one parcel or sort four.
Pay for every parcel *shipped* and there's a reason to catch the truck. Pay for
every parcel *handled* and sorting four earns four times the reward of shipping
one. The truck leaves empty.

Sometimes the most interesting result is finding out what you accidentally
taught the agent.

## What we're building

The author gives parcels their meaning. Hamlet supplies **primitives**, the
basic operations you combine to describe an experiment. In the dispatcher's
world you declare two numbers, how each action changes them, when the experiment
ends and which number earns a reward. The same operations could describe a
robot sorting parts or a fleet allocating supplies.

**Every experiment uses the same language.** You describe the world, the
information each agent receives, how it chooses and learns, and how you'll
judge the result. The compiler turns those declarations into a runnable
experiment. All scenario-specific behaviour belongs in the declarations.

Take an **inventory**. The goal is for you to build one entirely from
[Variable & Feature System (VFS) primitives](docs/architecture/PRIMITIVES.md#2-what-a-primitive-is).
Give a character a collection of objects. Decide whether a character can carry
three objects or as much weight as they can lift. Define how objects change
hands and what happens to a partly used tool when someone drops it.
Today's built-in item commands already provide simple slots. Rebuilding them as
an optional library is part of the same goal.

We plan to share [optional libraries of templates](docs/architecture/PRIMITIVES.md#4-templates-target-not-built)
for common constructions like this. Use one, edit it, share your own or build
the whole thing yourself. These libraries sit outside the engine. Every
template expands into the same primitives available to every author.

**It should be practical to build your own and efficient to run it.** Suppose
moving a tool between two known slots forces you to write a rule for every
pair of slots, or forces Hamlet to check every pair on every move. A template
could hide that cost. We'd look for the smallest reusable operation that
removes it. The same operation might help someone move a request between
queues. You still decide what carrying a tool means.

We favour doing more work once when Hamlet compiles your experiment if that
makes every step cheaper during training.

## Project status

**Hamlet is a pre-release alpha.** The design is changing quickly, and packs and
saved runs can break between versions. Check the [changelog](CHANGELOG.md) before upgrading.

**What works today.** You write an experiment as a folder of YAML files and run it from
the command line. Hamlet's compiler checks the files first. If something is wrong, it tells
you where. You can

- describe a world with or without a map, with its own rules, objects, rewards and endings
- [decide what every move does](docs/config-schemas/movement.md), such as falling or gliding
- choose the [brain](docs/config-schemas/brain.md) and [how it learns](docs/config-schemas/learner.md)
- train in many copies of the world at once, on a CPU or an NVIDIA GPU
- [move a learner between lessons](docs/config-schemas/practice.md) and back, and
  [keep the model with the best training result](docs/config-schemas/candidate.md)
- [compare two trained agents](docs/config-schemas/comparison.md) in the same held-out worlds
- [watch a world while it trains](docs/manual/UNIFIED_SERVER_USAGE.md#choose-what-the-viewer-shows),
  replay recorded episodes and [export them as video](docs/manual/VIDEO_EXPORT_USAGE.md).

**What is next.** Each world holds one agent today. The next milestone puts
[two workers in one world](docs/roadmap.md#two-workers-in-one-world). The [roadmap](docs/roadmap.md) lists later work.

**What isn't there yet.** Most of the vision is ahead of us.

- You need a text editor and a command line. There is no visual editor.
- There are no template libraries yet, so you write each construction yourself.
- You can't yet export a trained brain and keep training it in your own game.
- We don't claim that agents learn well in the example worlds. See
  [what we've measured](#held-out-learning-check).

The Python package is [`townlet`](pyproject.toml), so you'll also see the name
Townlet in commands and documentation.

## Who it's for

### Gaming enthusiasts and ML fans

Think **Garry's Mod, but for machine learning**. Give a worker a job, a bed
and a reason to save. Does the worker ever sleep? Change what a shift pays and
see whether that changes. Each world holds one worker today. The next milestone
puts [a second worker in the same town](docs/roadmap.md#two-workers-in-one-world).
What happens when they compete for the last shift?

You might start with a game mechanic you're curious about, or with an idea about
how machines learn. Either way, you should be able to change the experiment,
watch it play out and try the same idea in a different setting without writing code.

### Game developers

Imagine Paradox training an AI for *Stellaris* in a tiny model of one decision.
Should an empire invest its minerals in industry or keep a reserve for defence?
You can leave out most of the galaxy. Leave out the rival who might attack and
you've changed the problem.

The goal is to pre-train a brain in that small, faithful model using the same
primitives as any other author. Hamlet would give you the trained brain and
[a guide to its inputs, actions and decision timing](docs/architecture/EXPORT.md#scope).
**You write and own the game plugin.** You must be able to continue training
that same brain on experience from your game if you choose.

### ML researchers

The long-term ambition is for Hamlet to become an industry-standard compiler
for declarative machine learning experiments. A researcher should be able to
specify a world, a learner and an evaluation procedure, then run that experiment
without building a simulator first.

For now, that ambition guides the design. The author decides what counts as
success. The same compiler should be as useful for a [counter with no map](configs/reference/zyjkl/world.yaml)
as it is for a [survival game](configs/default_curriculum/).

## Quick start

**Explore without installing anything.** Open [the dispatcher's world](configs/reference/dispatch_a/world.yaml).
Look at what `SHIP` and `SORT` do. Now compare [reward A](configs/reference/dispatch_a/drive.yaml)
with [reward B](configs/reference/dispatch_b/drive.yaml). One pays for `dispatched`,
the other for `handled`. Both experiments ask the same question at the end.
**How often did a parcel actually ship?**

**Check a pack.** You need Git and [Python 3.14 or newer and uv](CONTRIBUTING.md#setting-up).
These commands download Hamlet, install its dependencies and check your first
[pack](docs/config-schemas/README.md), a folder of YAML files describing the experiment.

```bash
git clone https://github.com/tachyon-beep/hamlet
cd hamlet
uv sync --all-extras --locked
uv run python -m townlet.universe validate configs/reference/dispatch_a
uv run python -m townlet.universe check configs/reference/dispatch_a --level L0 --ticks 16 --seed 7
```

`validate` compiles the pack. `check` samples actions and shows `dispatch_rate`
for the last completed episode. You may see `Never legal: INTERACT` because
this world has no objects to interact with.

### Train an agent and watch it

Training, evaluation and the live server need Linux. The checks above don't.
Start training from the repository root. This works on a CPU.

```bash
uv run scripts/run_demo.py --config configs/default_curriculum --level L0_0_minimal \
    --episodes 200 --inference-port 8766 --watch-world w0
```

Leave it running until it prints `Live viewer WebSocket`. Then open a second terminal
in the repository root and start the viewer. It needs
[Node.js](frontend/README.md#prerequisites), version 24.15 or later in the 24.x series.

```bash
cd frontend
npm ci
npm run dev
```

Open <http://127.0.0.1:5173> and select **Connect**. You're watching `w0`, one of the
eight worlds the agent is learning in.

You don't need to finish the run. When you've seen enough, press Ctrl+C once in the first terminal.
Hamlet saves the last finished episode and stops, and the viewer's server stops with it. Press
Ctrl+C in the second terminal to close the viewer.

Left alone, training stops after 200 episodes. The level declares 10,000, so this is the start of a
longer run. All 200 can take hours, depending on your computer and on how long the episodes last.
Early ones may end within a few dozen steps. The limit is 1,000.

The results are in a dated folder under `runs/L0_0_minimal/`. Repeating the command starts a new
run in a new folder. To continue this one, [name its folder](docs/manual/UNIFIED_SERVER_USAGE.md#resume-or-rewind). To watch the saved agent play,
[start the viewer's server on that folder](frontend/README.md#connecting-to-the-backend).
The [training guide](docs/manual/UNIFIED_SERVER_USAGE.md) covers longer runs, resuming and recording.

To find out what a change of reward teaches,
[train both dispatchers and compare them](docs/config-schemas/comparison.md#try-the-dispatch-experiment).

### Held-out learning check

Did training help? On the easiest level in the
[December survival study](docs/experiments/learning-0.2.1.md) of 0.2.1, trained agents
lasted much longer than an agent that always waited. On two harder levels, they
spent almost all their time waiting. A [follow-up experiment](docs/experiments/teaching-quality-213.md)
showed that a simple hand-written strategy could do better on both.

### Transfer a policy

Inside Hamlet, a new training run can start with compatible weights from an
earlier one. Both packs need a `token_set` encoder, the same brain, and actions
and rewards that mean the same. The default curriculum uses another encoder, so
its brains can't transfer. The [transfer guide](docs/config-schemas/brain.md#transfer-a-trainable-policy-inside-hamlet)
shows how to check a pair before training. [Resuming a run](docs/manual/UNIFIED_SERVER_USAGE.md#resume-or-rewind)
continues its training history. Exporting a brain to another game is a separate,
future step.

<details>
<summary>Try a transfer between two Hamlet packs</summary>

Start with unused `runs/transfer-source` and `runs/transfer-target` directories.
Run these commands in order from the repository root, letting the first finish
before starting the second. Use only [checkpoints that you trust](SECURITY.md#trust-boundaries).

```bash
uv run scripts/run_demo.py --config configs/test/token_transfer_a --level L0_transfer \
    --episodes 1 --inference-port 8766 --checkpoint-dir runs/transfer-source/checkpoints

uv run scripts/run_demo.py --config configs/test/token_transfer_c --level L0_transfer \
    --episodes 1 --inference-port 8766 --checkpoint-dir runs/transfer-target/checkpoints \
    --transfer-checkpoint runs/transfer-source/checkpoints/run-*/checkpoint_save00001_next00001.pt \
    --source-db runs/transfer-source/metrics.db --source-config runs/transfer-source/config_snapshot \
    --source-level L0_transfer --parameter-policy partial --state-policy fresh_target
```

Here `partial` copies compatible parameters and leaves the rest at their initial
values. `fresh_target` starts the receiving learner with fresh training state.
`runs/transfer-target/metrics.db.transfer.json` records what carried over and
every declared meaning that changed. `training.log` lists up to twenty of
those changes. Keep the checkpoint, its digest, the metrics database, run
declaration and configuration snapshot together.

</details>

## Documentation

- [Explore the design by audience](docs/design/capability-map.md) to see what we want people to build.
- [Try the reference packs](configs/reference/README.md), from a lunchbox to an orbital foundry.
- [Write a pack](docs/config-schemas/README.md), [browse the example packs](configs/README.md) or
  [migrate a pack from 0.2.0, 0.2.1 or 0.3.0](scripts/README.md#migrate-020-packs-to-the-021-integration-schema).
- [Read the architecture](docs/architecture/HLD.md) and [design decisions](docs/architecture/DECISIONS.md).
- [Find a guide](docs/README.md) or [contribute](CONTRIBUTING.md).

## License

[MIT](LICENSE) © 2025–2026 John Morrissey.
