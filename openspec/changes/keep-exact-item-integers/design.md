# Design

## Context

Item members share [one float32 table](../../../src/townlet/vfs/registry.py), one row per object and one column per member. Ordinary integers have their own exact storage.

## Goals / Non-Goals

**Goals:** The same meaning of `int` for every owner.

**Non-Goals:** Computed item members, integer bounds on any owner, and integer vectors on items.

## Decisions

### Add a second table

Keep decimals and references where they are, and add an exact table for integers with the same rows. Widening the whole table to 64-bit decimals would double its size and still fail above 2^53.

### One lookup

A member resolves to a table and a column at compile, so that a read has no branch.

## Risks / Trade-offs

- [A path still assumes one table] → Search for every use of the item table, and test spawn, removal, reuse, collections, loops, saves and observation with a mixed group.
