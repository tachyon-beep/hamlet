# Design

## Context

[`_load_latest_checkpoint`](../../../src/townlet/demo/live_inference.py) matches a save to the experiment after it has let go of the open episode. On a manual refresh that ends the episode for nothing. With automatic loading, no episode is open, and the refusal travels up to the play loop, which stops. The [cache step](../../../src/townlet/universe/compiler.py) publishes and cleans up inside one `except`. The dashboard has a second copy of the colour rule.

## Goals / Non-Goals

**Goals:** A refused save costs the viewer nothing but a message.

**Non-Goals:** Changing the default colours, which is [K8](../../gap-analysis-0.3.0.md#choices), and splitting the item sequence.

## Decisions

### Remember the refused digest

A refused save is identified by its digest, so a corrected file at the same place is tried again.

## Risks / Trade-offs

- [A viewer keeps an old policy without noticing] → The refusal stays visible until a newer save loads.
