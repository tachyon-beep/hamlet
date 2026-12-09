# Townlet documentation

Start with the root [README](../README.md) for what Townlet is and how to run it. This page
says where everything else is and how far to rely on it.

> **Source code is the authority.** Townlet is mid-rewrite and some documents describe designs
> that are only partly built. When a document and `src/townlet/` disagree, the code is right, and
> where a document disagrees with the root README, the README is right. Several reference pages
> open with a dated banner listing what is known to be out of date; read it before the body.
>
> The six documents in [architecture/](architecture/) are the architecture of record, and the
> code is being brought into line with them. Older design documents that had drifted have been
> removed from the published tree; they remain in git history.

## By task

| I want to… | Read |
| --- | --- |
| Run training and the live viewer | [manual/UNIFIED_SERVER_USAGE.md](manual/UNIFIED_SERVER_USAGE.md) |
| Write or change a config pack | [config-schemas/](config-schemas/), starting with [declarations.md](config-schemas/declarations.md) and [variables.md](config-schemas/variables.md); the packs under `configs/` are working examples |
| Understand how the system fits together | [architecture/HLD.md](architecture/HLD.md) |
| Understand where the project is going | [vision.md](vision.md) |

## Directory guide

| Directory | Contents | Reliability |
| --- | --- | --- |
| [architecture/](architecture/) | Six-document design set: [HLD](architecture/HLD.md), [compiler](architecture/COMPILER.md), [spatial substrates](architecture/STRATA.md), [universe as code](architecture/UAC.md), [brain as code](architecture/BAC.md), [variables](architecture/VFS.md) | Reviewed against source in August 2026. |
| [config-schemas/](config-schemas/) | Reference for each declaration family | Current, except pages carrying a staleness banner. The DTOs in `src/townlet/config/` are authoritative. |
| [design/](design/) | The token observation design spec | Accepted designs that the code cites. |
| [manual/](manual/) | Operator guides: training and the live viewer, TensorBoard, replay, video export, POMDP support | Current. |
| [remediation/](remediation/) | Working records for the in-flight compiler, VFS, strata and effects remediation | Temporary; removed when that work finishes. |

## Common traps

- **Never copy an observation width or action count from a document.** Ask the compiled
  artifact: `UniverseCompiler().compile(...).get_level(...).token_spec.total_dims`. Every literal
  written down so far has gone stale.
- **The reward is the `drive` declaration**, conventionally `drive.yaml`: one at pack scope, which a level may replace whole with its own. `drive_as_code.yaml` does not exist.
- **`configs/global_actions.yaml` and `configs/templates/` do not exist.** `actions.yaml` lives at
  pack level.
- **`substrate.yaml` is called `stratum.yaml`** in real packs.
- **Default curriculum levels share the pack's world unless they replace it.** Grid size and
  boundaries live in `arena.yaml`: L1–L3 use the pack-scope one, and L0_0 and L0_5 replace it
  with their own. L0_0 and L0_5 also deploy fewer affordances and author their own drives.

## Writing new documents

- Date any status claim, and say what you checked it against.
- Cite source paths rather than restating behaviour that will change.
- Do not write a dimension, hash or coverage figure you have not just measured.
- Some pages still cite numbered decision records (`PDR-NNNN`) or `internal/` paths. Those
  records are not part of the published repository.
