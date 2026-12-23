# Design

## Context

The [grid schema](../../../src/townlet/config/stratum_config.py) accepts two or three axes, and `gridnd` accepts four or more. The shared [grid geometry](../../../src/townlet/substrate/grid_geometry.py) already works for any number of axes.

## Goals / Non-Goals

**Goals:** The simplest world with space.

**Non-Goals:** Networks, mixed axes and direct control.

## Decisions

### Add a topology, not a type

`grid` with `topology: line`. Lowering the minimum of `gridnd` would give the moves generic axis names.

### One orientation

The viewer draws the line left to right.

## Risks / Trade-offs

- [Code tests for two or three axes by number] → Search for each such test, and run the grid suites with one axis.
