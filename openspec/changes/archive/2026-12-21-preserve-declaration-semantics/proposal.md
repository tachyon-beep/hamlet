# Proposal

## Why

On 0.2.1 a [filename change](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/compiler-gap-analysis.md#a-rename-changed-the-experiment)
turned a paid shift into a rest. A tool could also hide both targets by editing
the compiled settings without changing the identities used for resume.

## What Changes

- **BREAKING** Require explicit precedence when several fragments contribute
  to an order that affects behaviour or the model interface. Preserve list order,
  deterministic discovery and both source locations on a collision.
- Bind execution to a validated, immutable description. Distinguish the source
  fingerprint from the meaning of the selected level, including launch overrides.
- **BREAKING** Reject Boolean seeds and episode limits wherever integers are
  required. Report the precise field and source. Refuse inert behavioural settings.
- Show the selected brain, actions, phases, seed and limits before use. Surface
  known clipping, ambiguous item readings and cost warnings at compile and
  trainer pre-run. Identify which findings depend on a sample.

## Capabilities

### New Capabilities

- `declaration-order` — Discover, combine and order declarations independently of filenames.
- `compiled-experiment` — Protect effective settings and identities through inspection, reuse and launch.
- `author-diagnostics` — Explain refusals, substitutions and warnings at the point an author can act.

### Modified Capabilities

## Impact

[Recovery obligation 1](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#1-run-the-declarations-the-author-meant)
covers the family registry, pack parser, typed configuration, cache, inspection,
authoring API and training preflight. Update affected packs, references and
persisted versions together. Preserve the current override rules. Standalone
distribution, starter expansion, new interaction choices and automatic
curricula stay outside this change.
