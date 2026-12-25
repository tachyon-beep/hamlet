# execution-profile Specification

## Purpose

Tell an operator when identical results are promised, and when a machine or library has changed enough that they are not.

## Requirements

### Requirement: The profile is recorded

Hamlet SHALL record the Hamlet, Python and PyTorch versions, the device type and model, and the CPU thread count with each save and evaluation report.

#### Scenario: Share a recipe

- **WHEN** an operator inspects a finished run
- **THEN** they can read every part of the profile that the result depends on

### Requirement: A changed profile is disclosed

When a resume runs on the recorded device but another part of the profile differs, Hamlet SHALL name each difference before training continues and record that exact continuation was not promised from that point.

#### Scenario: Fewer threads

- **GIVEN** a save made with 4 CPU threads
- **WHEN** the run resumes with 1
- **THEN** the operator sees both values before the first new batch
- **AND** the run continues, and its record marks the change

#### Scenario: Nothing changed

- **WHEN** the run resumes on the same profile
- **THEN** no warning appears

### Requirement: An unsupported system is refused at the start

Hamlet SHALL refuse to train, serve or evaluate on a system it does not support, before it opens any output, and SHALL name the supported systems.

#### Scenario: Training on Windows

- **WHEN** a Windows user runs the training command, or asks for its help
- **THEN** one message says that training needs Linux
- **AND** no import error appears

#### Scenario: Checking a pack elsewhere

- **WHEN** the same user validates a pack
- **THEN** validation still works
