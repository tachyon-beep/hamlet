# Presentation Configuration (`presentation` declaration)

---
## AI-Friendly Frontmatter

**Purpose**: How an observer (the live viewer or an exported video) *shows* a universe — which variables
are drawn as bars, labels, value formats, colours, critical thresholds, affordance icons and colours —
declared by the pack, optional, observer-only.

**When to Read**: Building a showcase / "locked" pack that should render prettified stats;
changing how the frontend renders meters or affordances; wondering why the frontend no longer
shows `$` for a meter called `money`.

**AI-Friendly Summary**:
The `presentation` declaration is **optional** and **observer-only**. The universe compiler
discovers it by content like every other pack-scope family (the filename is transport —
`presentation.yaml` is a convention, `display.yaml` works the same), resolves its meter and
affordance references in stage 5, and carries the parsed `PresentationConfig` on the artifact as
`CompiledUniverse.presentation`. The live-inference server reads it from the artifact and forwards
it on the `connected` message. It enters no semantic hash — presentation cannot change
observations, rewards, transitions, or checkpoint compatibility. **Absent is the honest
default**: every exposed, bounded agent-scope scalar renders from its declared `bounds`,
uniformly (bar = fraction of the declared range, value shown plainly, coloured by value), and no
meter is ever marked critical: "critical" is a threshold the pack declares
(`critical_below` / `critical_above`), never inferred. No site — compiler, server or frontend — may infer
presentation from a variable's or affordance's name. An entry for a meter or affordance the pack
does not declare is a located compile refusal (`[UAC-RES-PRESENTATION] file:line`), not an
ignored key.

**Reading Strategy**:
- **Quick**: "Schema" below is the whole surface — three format kinds, two entry types.
- **Example**: `configs/default_curriculum/presentation.yaml` declares every bar plainly, colours
  by value, and marks energy and health critical below 0.2.

**Related Documents**:
- `docs/config-schemas/variables.md` — a bar's bounds are its variable's `bounds`; the honest
  default renders from these.
- `docs/config-schemas/terminals.md` — what actually ends an episode. A critical threshold is a
  cue for the person watching; it ends nothing.
- `src/townlet/config/presentation_config.py` — the DTO.
- `src/townlet/universe/compiler.py` (`_resolve_presentation`) — the stage 5 reference check.
- `src/townlet/demo/presentation.py` — the bar roster and presentation payloads.
- `frontend/src/utils/formatting.js` — the honest rendering rules on the consumer side.

---

**Status**: In production (live-inference server, frontend and video export), 2026-12-22.
**Version**: 1.0

---

## Overview

1. **Default: honest.** Every meter renders from its declared range, uniformly. A meter called
   `money` is a normalised variable like every other meter and is shown as one.
2. **Opt-in: declared.** A pack may declare how a variable is presented. A showcase pack turns
   currency formatting on deliberately; the curriculum packs do not.
3. **Never: inferred.** Neither the server nor the frontend decides a variable is money because
   it is *named* `money`. That would be the presentation layer knowing what the game is.

The `presentation` declaration is **observer-only**. Configure observations, rewards and
transitions through their own declarations, not through `presentation`.

## Where it lives, who reads it

```
configs/<pack>/
├── stratum.yaml, variables.yaml, ...     # substrate and world declarations
├── groups.yaml                           # agent members declare each meter’s bounds
└── presentation.yaml                     # OPTIONAL observer settings; discovered by content
```

- Discovered by the universe compiler as the pack-scope `presentation` family: a document whose
  `presentation` wrapper contains `version`, `meters` and `affordances`, in any `.yaml`/`.yml` under
  the pack root (see [declaration discovery](declarations.md)). The filename is transport.
- Validated in two places, both at compile time: `PresentationConfig` at parse (stage 1:
  fields, format kinds, CSS colours, finite thresholds), and in stage 5
  (`[UAC-RES-PRESENTATION]`): each meter entry must name a bounded agent-scope scalar of the
  pack's [agent group](groups.md), its critical thresholds must lie inside that variable's bounds with
  `critical_below < critical_above`, and each affordance entry must name an affordance of the
  pack's `groups` declaration.
- Carried on the artifact as `CompiledUniverse.presentation` (`None` when absent) and
  serialized with it. Compiling a pack with and without the declaration retains identical
  `groups_hash`, `items_hash`, `brain_hash`,
  `variables_hash`, `affordances_hash`, `vfs_hash`, `observation_schema_hash`, `action_schema_hash`,
  `transition_graph_hash` and `drive_hash` (`tests/test_townlet/unit/demo/test_presentation.py`),
  and no checkpoint gate compares it: a run resumes across a changed label, colour or critical
  threshold. The compiler's *cache key* hashes every discovered
  document, so adding the declaration invalidates a compile cache — a transport-cache effect, not
  an execution-semantic change.
- Read by the live-inference server from the compiled universe it already holds
  (`LiveInferenceServer._build_observer_metadata`, `_affordance_icon`); nothing re-opens a file.
- Forwarded to the frontend on the `connected` message as `presentation` (or `null`), next to
  `meters` (the bars: name, agent-state column and declared bounds — see "Payload").

## Schema

```yaml
presentation:
  version: "1.0"                       # required, pinned

  meters:                              # required (may be {}), keyed by variable id; drawn in this order
    money:
      label: Money                     # display label
      format:                          # exactly one of the three kinds
        kind: currency                 # plain | percent | currency
        symbol: "$"                    # currency ONLY (forbidden on the other kinds)
        decimals: 0                    # all kinds, ≥ 0
      color: "#fbbf24"                 # a CSS colour for the bar, or null: coloured by value
      critical_below: null             # marked critical while the value is below this, or null
      critical_above: null             # marked critical while the value is above this, or null
    energy:
      label: Energy
      format: {kind: plain, decimals: 2}
      color: null
      critical_below: 0.2
      critical_above: null

  affordances:                         # required (may be {}), keyed by affordance name
    EAT:
      label: Eat
      icon: "🍽️"                       # glyph rendered for the affordance
      color: "#4caf50"                 # a CSS colour for its marker, or null: the neutral marker
```

**Field rules**

| field | type | notes |
|---|---|---|
| `version` | `"1.0"` | required |
| `meters.<name>` | entry | `<name>` must be a bounded agent-scope scalar the pack's `variables` declare |
| `meters.<name>.label` | non-empty string | required |
| `meters.<name>.format.kind` | `plain` / `percent` / `currency` | required |
| `meters.<name>.format.decimals` | int ≥ 0 | required on every kind |
| `meters.<name>.format.symbol` | non-empty string | required for `currency`, forbidden otherwise |
| `meters.<name>.color` | CSS colour or `null` | required; a hex colour (`#rgb`, `#rgba`, `#rrggbb`, `#rrggbbaa`), a CSS named colour, or an `rgb()`/`hsl()`/`hwb()`/`lab()`/`lch()`/`oklab()`/`oklch()` function; `null` colours the bar by value (see below) |
| `meters.<name>.critical_below` | finite number or `null` | required; in the variable's own units, inside its declared bounds; `null` declares no cue from below |
| `meters.<name>.critical_above` | finite number or `null` | required; as above, from above; when both are set, `critical_below < critical_above` |
| `affordances.<name>` | entry | `<name>` must be an affordance the compiled universe declares |
| `affordances.<name>.label` | non-empty string | required |
| `affordances.<name>.icon` | non-empty string | required |
| `affordances.<name>.color` | CSS colour or `null` | required; the same colours as a meter's; `null` draws the neutral marker every undeclared affordance gets |

Every model is `extra="forbid"`; a declared entry declares **all** of its fields (no partial
entries, no per-field defaults). With a declaration, the viewer draws exactly the meters it lists,
in the order listed; affordances you do not list get the honest default glyph and the neutral marker.

**Colour.** A declared colour is used as written. `color: null` colours the bar by the fraction
of its declared range: above 0.6 the success colour, above 0.3 the warning colour, otherwise the
error colour (`frontend/src/utils/formatting.js: meterColor`). An affordance has no value to
colour by, so `color: null` gives it the one neutral marker.

**Exported video.** `export_episode_video` and `batch_export_videos` take the same
declaration as `presentation`. They use its labels and its meter and affordance colours, and the
neutral marker for the rest. The argument is required: pass `None` for neutral. On the command line,
`python -m townlet.recording export` and `batch` take the pack as `--config`. Matplotlib cannot draw every CSS colour. One it cannot read, such as
`oklch()`, is drawn neutral with a warning that names it. Without a presentation every marker is
neutral, whatever the affordance is called, and the command says so.

**Critical.** A meter is critical while its value is strictly below `critical_below` or strictly
above `critical_above`. The viewer pulses its bar, notes "critical below X" under it, logs a
critical event, and lists it on the episode summary. A threshold is a cue for the person
watching: it changes nothing the agent observes and ends nothing. An episode ends only by an
authored terminal.

**Format kinds**

- `plain` — the raw value with `decimals` places (`22.5`).
- `percent` — the value as a percentage of the meter's declared `bounds` range, with `decimals`
  places (`85%`). Note this is *of the declared range*, not `value × 100`.
- `currency` — `symbol` followed by the raw value with `decimals` places (`$23`). Use this format in
  showcase packs. The curriculum packs demonstrate the standard display.

## The honest default (what you get without the file)

The frontend draws every exposed, bounded agent-scope scalar, in declaration order, from the
`meters` payload alone:

- **bar width / `aria-valuenow`** = `(value − bounds.min) / (bounds.max − bounds.min)`, clamped
  to [0, 1] — a large-range meter is a mostly-empty bar, not a bar pegged at 100%;
- **value** = the raw number, precision chosen from the range width (range ≤ 1 → 2 decimals,
  ≤ 100 → 1, else 0) — never `%`, never a currency symbol;
- **colour** = by value, as for `color: null` above;
- **critical** = never: no threshold is declared;
- **affordance colour** = one neutral marker for every affordance;
- **affordance glyph** = a deterministic abbreviation of the affordance name, never a lookup
  table: split on non-alphanumerics; two or more words → first letter of each of the first three
  (`DRINK_WATER` → `DW`, `CLEAN_HOUSE` → `CH`); one word → its first two characters (`EAT` →
  `EA`); upper-cased (`frontend/src/utils/formatting.js: nameGlyph`);
- **episode summary** = no meters are listed. With a declaration, a meter appears when its
  value is past a declared threshold ("critical") or within 10% of the range of one ("low"),
  shown with its declared format; a meter with no declared threshold never appears, whatever
  its magnitude.

## Payload (what the server sends)

On `connected`:

```json
"meters": [
  {"name": "energy", "index": 0, "bounds": {"min": 0.0, "max": 1.0}},
  ...
],
"presentation": null
```

`index` is the variable's column in the agent state, where the server reads the value it sends.

`presentation` is `null` or the validated file as JSON (`{"meters": {...}, "affordances": {...}}`).
Per-affordance `icon` in `state_update.grid.affordances[]` is the declared icon or `null`.

What could change a meter comes from the compiled declarations, not from this file.
`possible_writers(compiled, level)` in `src/townlet/universe/inspection.py` lists each variable
with the actions, affordances, rules, effects, items, samples and formulas declared to write it, and the
variables that each reads to do so. The viewer labels them **Possible causes**. They are not observed on any tick.

## Failure modes (all loud, all at compile time)

| mistake | result |
|---|---|
| entry for a meter/affordance the pack does not declare | `[UAC-RES-PRESENTATION] <file>:<line>` in stage 5, naming the offender and the declared set |
| critical threshold outside the variable's bounds, or `critical_below >= critical_above` | `[UAC-RES-PRESENTATION] <file>:<line>` in stage 5 |
| `color` that is not a CSS colour, or a threshold that is not a finite number | `[LOAD_ERROR]` at parse |
| `symbol` on a non-currency format, or missing on `currency` | `[LOAD_ERROR]` at parse |
| unknown `kind`, missing field (including either `color`, `critical_below` or `critical_above`), stray key, wrong `version` | `[LOAD_ERROR]` at parse |
| `presentation` wrapper missing one of `version` / `meters` / `affordances` | `[LOAD_ERROR]` at parse |
| unrecognised wrapper | `[DECLARATION_UNKNOWN]` at discovery |
| declaration absent | the viewer uses the ordinary labels and colours |

## Changing the agent’s observation

Presentation affects only the viewer. To change the reading the agent receives,
edit [the variable's normalization](variables.md) in the agent group's `members`.
That setting affects the compiled identity and checkpoint compatibility.
