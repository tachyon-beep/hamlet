# Proposal

## Why

Schoolyard still requires a verdict for every named ending and a preferred
direction for every measure on `39d876df33f`. In the [transaction experiment](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/uac-gap-analysis.md#who-decides-when-to-stop),
ending on turn 500 also suppressed that turn’s ordinary payment.

## What Changes

- Let the author use one VFS fact for reporting, stopping, payment or several
  of these. Record who was involved, which conditions held and which ending
  took precedence. A world can finish without declaring anyone a winner.
- Restore BAC control of the total delivered after curiosity and shaping.
  For work worth 2 and novelty worth 1, a declared cap of 2 pays 2 everywhere.
  Warn when the calculation can invalidate the shaping guarantee. Keep the
  learner’s target transformation separate.
- Preserve what each term contributed and what was paid through sampling,
  recording, evaluation and recovery. Evaluate each draw and novelty once.
- Let authors count outcomes for a chosen perspective or simply report a
  reading. Show who qualified and what happened when nobody did.
- **BREAKING** Replace compulsory verdicts and implicit payment rules with
  explicit declarations. Update packs, report consumers and persisted
  formats together. Refuse stale experiments and insufficient replay data.

## Capabilities

### New Capabilities

- `world-endings` — Named events, authored stops and reasons a world finished.
- `delivered-rewards` — Brain-owned reward calculations and retained contributions.
- `authored-measures` — Perspective, sample selection, aggregation and optional ranking.

### Modified Capabilities

## Impact

[Obligation 5](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#5-separate-the-event-the-payment-and-the-result)
covers terminal, drive and measure declarations, the reward and replay
paths, checkpoints and outcome fields consumed by reports and viewers.
Use [4’s interaction facts](../2026-12-21-preserve-world-interactions/proposal.md)
and give [6](../2026-12-21-explain-training-and-comparisons/proposal.md) the selected
measure and eligible samples. Independent participant departures, dynamic
rescoring, curriculum changes and viewer redesign have separate scopes.
