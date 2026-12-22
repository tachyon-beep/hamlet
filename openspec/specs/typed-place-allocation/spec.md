# typed-place-allocation Specification

## Purpose

Let an author allocate one of several typed places on an offer with ordinary VFS declarations, so selection, admission and release are editable without Python.

## Requirements

### Requirement: Source-bound reads and writes

An action with a declared `source_affordance` SHALL be able to read its bound row by bare member id in its transition values and conditions, and SHALL be able to update only that row with ordinary writes in any action phase. Binding a row SHALL confer no movement, proximity check or interaction.

#### Scenario: Writing the bound row

- **GIVEN** RESERVE is bound to WORK and another affordance declares the same members
- **WHEN** RESERVE writes `holder_a`
- **THEN** only WORK's row changes

### Requirement: One authored decision per request

A pack SHALL be able to select the first eligible empty place, record the selection or refusal once and let later writes, rewards and reports read that same decision. The author SHALL define eligibility, search order, repeat admission, release and the consequences of refusal.

#### Scenario: Grant, refusal and release

- **GIVEN** the [two-place example](../../../docs/config-schemas/enabled_actions.md#selecting-a-place-once)
- **WHEN** a worker reserves twice, requests a third time, releases the first place and reserves again
- **THEN** the first two requests record places 0 and 1, the third records a refusal while the worker still holds both places, the release clears only place 0 and the last request records place 0

#### Scenario: Changing policy without Python

- **WHEN** the author reverses the search order or refuses repeat requests by editing declarations only
- **THEN** the selections follow the edited rule on fresh compilation and after reload

### Requirement: Width, limits and bounds stay independent

Hamlet SHALL keep a target's physical width, the author's limit on a request and its numeric value bounds independent. Existing numeric payload claims SHALL keep working until an equivalent typed composition replaces them.

#### Scenario: A narrower authored limit

- **WHEN** the author sets `open_places` to 1 on an offer with two places
- **THEN** the second request is refused although a place is empty, the storage width is unchanged and an existing holder is left in place

### Requirement: Places stay world-local through recovery

Typed places SHALL refer only to occupants in their own world, SHALL be remapped with their occupants when persistent world rows are permuted and SHALL survive compilation, reload and resume with the same decisions.

#### Scenario: Resume with permuted worlds

- **GIVEN** two worlds whose workers each hold one place
- **WHEN** the run resumes with the persistent world rows permuted
- **THEN** each place still refers to its own world's worker and the next request makes the same decision as the uninterrupted run
