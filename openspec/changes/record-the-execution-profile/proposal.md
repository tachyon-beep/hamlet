# Proposal

## Why

Hamlet promises that a resume on [the same execution profile](../../../docs/architecture/RUNTIME.md#81-what-is-promised) matches an uninterrupted run, and that a shared recipe reproduces on one. Nothing defines the profile, and only the device name is checked ([G24](../../gap-analysis-0.3.0.md#not-documented)). Nothing tells a user that training needs Linux either (G11, G22).

## What Changes

- Define the execution profile and record it in every save, run and evaluation report.
- Warn on resume when the profile differs, and say that exact continuation is no longer promised.
- Refuse to start training, serving or evaluation on an unsupported system with one plain message.
- State the supported system in the README, CONTRIBUTING and RUNTIME.

## Capabilities

### New Capabilities

- `execution-profile`: What must match for two runs to give identical results, and where Hamlet runs.

### Modified Capabilities

None.

## Impact

Checkpoint contents, the run database, the resume path, three entry points and four documents. The checkpoint format moves.

**Order.** Fourth. It changes the save format, so land it with change 3 if possible.
