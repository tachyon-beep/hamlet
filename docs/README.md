# Townlet documentation

Start with the root [README](../README.md) for what Townlet is and how to run it. This page
says where everything else is and how far to rely on it.

For the design, start with the [architecture overview](architecture/HLD.md) and
[later decisions](architecture/OPEN_QUESTIONS.md#later-amendments).
The chapters distinguish working features, agreed targets and proposals.
The [change history](architecture/CHANGES.md) keeps the original numbering and reasoning
of the earlier rulings.

## By task

| I want to… | Read |
| --- | --- |
| Run training and the live viewer | [manual/UNIFIED_SERVER_USAGE.md](manual/UNIFIED_SERVER_USAGE.md) |
| Write or change a config pack | [config-schemas/](config-schemas/README.md) |
| Find a pack to copy or learn from | [Reference packs](../configs/reference/README.md), the [index of `configs/`](../configs/README.md) and the packs in [examples/](../examples/) |
| Find where an old field or mechanic went | [concepts-index.md](concepts-index.md) |
| See what has been measured | [experiments/](experiments/), starting with the [0.2.1 learning study](experiments/learning-0.2.1.md) |
| Build an editor or explain a validation error | [Python authoring queries](config-schemas/authoring.md) and [compiler diagnostics](compiler-diagnostics.md) |
| Interpret a live decision, recording or comparison | [Visualisation](architecture/VISUALISATION.md) |
| Understand how the system fits together | [architecture/HLD.md](architecture/HLD.md) |
| Understand where the project is going | [vision.md](vision.md) and the [roadmap](roadmap.md) |
| Find a design decision and why it was made | [architecture/OPEN_QUESTIONS.md](architecture/OPEN_QUESTIONS.md) (q1–q66 and later amendments) and [architecture/CHANGES.md](architecture/CHANGES.md) |

## Directory guide

| Directory | Contents | Reliability |
| --- | --- | --- |
| [architecture/](architecture/) | [HLD](architecture/HLD.md), [compiler](architecture/COMPILER.md), [spatial substrates](architecture/STRATA.md), [universe as code](architecture/UAC.md), [brain as code](architecture/BAC.md), [variables](architecture/VFS.md), [agents](architecture/AGENTS.md), [runtime](architecture/RUNTIME.md), [visualisation](architecture/VISUALISATION.md), [curriculum as code](architecture/CAC.md), [experiments](architecture/EXPERIMENTS.md), [reference experiments](architecture/REFERENCE_EXPERIMENTS.md), [primitives and templates](architecture/PRIMITIVES.md), [model export](architecture/EXPORT.md); decisions log: [OPEN_QUESTIONS](architecture/OPEN_QUESTIONS.md), [CHANGES](architecture/CHANGES.md) | Each chapter marks what is built and what is not. The [status table](architecture/HLD.md#4-honest-status) summarises it. Historical reviews keep their own dates and revisions. |
| [config-schemas/](config-schemas/README.md) | Reference for each declaration family | Current, except pages carrying a staleness banner. The DTOs in `src/townlet/config/` are authoritative. |
| [design/](design/) | Designs by subject, starting with the [capability map](design/capability-map.md). Also build records: the [token observation design](design/2026-08-22-token-observation-representation-design.md), [token identity v3](design/token-identity-v3.md), [groups and capacity](design/a44-groups-and-capacity.md), the [item identity review](design/item-identity-review.md) and [selector](design/item-identity-selector.md), and the [Python and PyTorch upgrade report](design/python-pytorch-upgrade.md) | The subject pages describe the intended design, and say what is built. The two token designs, the groups design and the selector are built. The item identity review is historical. The upgrade report is a proposal. Read the note at the top of each page first. |
| [experiments/](experiments/) | Dated investigations and measured results | Each page states its question, date or issue, and the revision it measured. The `teaching-quality-213` pages belong to an [open investigation](https://github.com/tachyon-beep/hamlet/issues/213). |
| [concepts-index.md](concepts-index.md) | Where each retired field or mechanic went | Current. |
| [../configs/](../configs/README.md) | Packs that run, templates and test packs | Current. CI validates every pack. |
| [../examples/](../examples/) | Editable packs with a guide each: [collections](../examples/collections/README.md), [falling and gliding](../examples/side_view/README.md), [Schoolyard](../examples/schoolyard/README.md) and [transaction alerts](../examples/transaction-alerts/README.md) | Current. |
| [manual/](manual/) | Operator guides: training and the live viewer, TensorBoard, replay, video export, POMDP support | Current. |

## Common traps

- **Never copy an observation width or action count from a document.** Ask the compiled
  artifact: `UniverseCompiler().compile(...).get_level(...).token_spec.total_dims`. Every literal
  written down so far has gone stale.
- **The reward is the `drive` declaration**, conventionally `drive.yaml`: one at pack scope, which a level may replace whole with its own.
- **Default curriculum levels share the pack's world unless they replace it.** Grid size and
  boundaries live in `arena.yaml`: L1–L3 use the pack-scope one, and L0_0 and L0_5 replace it
  with their own. L0_0 and L0_5 also deploy fewer affordances and author their own drives.

## Writing new documents

- Date any status claim, and say what you checked it against.
- Cite source paths rather than restating behaviour that will change.
- Do not write a dimension, hash or coverage figure you have not just measured.
- Cite a design decision by its ruling number in
  [OPEN_QUESTIONS](architecture/OPEN_QUESTIONS.md) (for example q27), not by other decision
  records or tracker ids. Do not cite `internal/` paths: those audits are not part of the
  published repository (ruling q37).
