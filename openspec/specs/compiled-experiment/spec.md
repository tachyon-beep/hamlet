# compiled-experiment Specification

## Purpose

Operators and tools can rely on a compiled level to describe exactly what will run and what a saved experiment can resume.

## Requirements

### Requirement: Stable executable contents
Once validated, a compiled experiment SHALL keep all effective settings, bindings and associated identities consistent for every reader. Editing a returned value SHALL either fail or leave the executable product unchanged.

#### Scenario: Mutate nested level settings
- **GIVEN** a globally visible level with two observable targets
- **WHEN** a reader attempts to set partial vision and range 0.1 through the selected level, the collection of levels or a nested alias
- **THEN** a fresh worker at the original start still sees both targets under the original level and resume identities
- **AND** the same protection holds after a cache hit and after saving and loading the artifact

#### Scenario: Change through a supported edit
- **WHEN** the author makes that change in the source and recompiles the example
- **THEN** the new worker sees neither target at that start and the affected level and resume identities change
- **AND** the original compiled experiment retains its original view

#### Scenario: Mutable execution state
- **WHEN** two consumers run one compiled experiment and one changes live state
- **THEN** the underlying declarations, bindings and other consumer’s initial state remain unchanged

### Requirement: Consistent checked reuse
Fresh compilation, compatible cache reuse and loading the same artifact SHALL yield equivalent effective declarations, identities and observable decisions under identical conditions. Stale or inconsistent content SHALL never be executed under the recorded identity.

#### Scenario: Source changes between discovery and publication
- **WHEN** a contributing declaration changes during compilation
- **THEN** no product combining the earlier fingerprint and later executable content is published or launched

#### Scenario: Edit between launch selection and compilation
- **WHEN** an edit changes a selected level after discovery but before compilation finishes
- **THEN** the launcher either resolves selection, diagnostics, identities and execution from one consistent source snapshot or refuses the launch before changing run data

#### Scenario: Inspect a detached copy
- **WHEN** a stored product is inspected without matching current sources
- **THEN** inspection distinguishes recorded origins from verified local locations and states the freshness of the available evidence

#### Scenario: Reorganise a pack with a sampled rule
- **GIVEN** an ordered fragment with a command draw and a named formula reading a saved sample
- **WHEN** a same-scope split or rename preserves declared order and the level runs fresh, from cache and after reload
- **THEN** effective identities, per-world draw counts and values by site, formula results and action effects match the control
- **AND** source diagnostics point to the reorganised declarations

#### Scenario: Incompatible stored product
- **WHEN** an artifact carries an obsolete contract or contradicts its recorded effective contents
- **THEN** direct loading fails with an actionable reason
- **AND** a pack launch can obtain a current product only by validating compatible content or recompiling from source

### Requirement: Inspectable launch choices
Inspection and launch SHALL identify the chosen level, effective brain and any replacement, ordered action meanings, rule phases and precedence, seed, limits and the origin or derivation of effective choices. A validated launch override SHALL produce a separately identified view.

#### Scenario: One level replaces the brain
- **WHEN** a level replaces the pack encoder widths [256, 128] with [64, 64]
- **THEN** human and structured inspection show both brain identities, the replacement source and which brain will run
- **AND** the operator receives notice before training uses it

#### Scenario: Override a seed
- **GIVEN** a pack declaring seed 42
- **WHEN** the operator launches with seed 41
- **THEN** the effective run and resume identities match the equivalent pack authored with seed 41
- **AND** both declared and effective seeds and the override source remain visible
- **AND** later use of the original product still selects 42 and cannot silently resume the seed 41 run

### Requirement: Clean-up cannot undo a success

Once a new artifact is published, Hamlet SHALL report the compile as successful. A failure to remove an older artifact SHALL be a separate warning that names the file.

#### Scenario: Two compiles at once

- **WHEN** another process has already removed the old artifact
- **THEN** the compile succeeds and exits with status 0

#### Scenario: An old file that cannot be removed

- **WHEN** the old artifact is protected
- **THEN** the compile succeeds and a warning names that file
- **AND** inspecting the pack still reads the new artifact
