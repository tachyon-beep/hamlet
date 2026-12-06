# Changelog

Notable changes to Townlet are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Townlet is pre-release and makes no
compatibility promises between versions; see the [README](README.md#project-status).

## [Unreleased]

First public pre-release, version 0.1.0.

- A universe compiler that turns a YAML config pack (variables, meters, affordances, effects,
  items, actions, arena, drive, terminals, brain and learner) into one frozen, hash-carrying
  `CompiledUniverse`.
- A vectorized PyTorch runtime: N independent worlds per batch, token observations, grid,
  N-dimensional, continuous and aspatial substrates, and partial observability.
- Declarative rewards (drive as code) with extrinsic, intrinsic and shaping terms.
- DQN-family learners with feedforward, token-set and recurrent brains, checkpointing with
  exact resume, and a live Vue viewer.

Development before this release is recorded in git history.
