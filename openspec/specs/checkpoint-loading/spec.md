# checkpoint-loading Specification

## Purpose

Let a person open a save, their own or someone else's, without giving the file a way to run code.

## Requirements

### Requirement: A save is read as data

Hamlet SHALL open every checkpoint without executing anything the file contains, for resume, serving, evaluation, comparison and transfer.

#### Scenario: A save with something else inside

- **GIVEN** a checkpoint edited to contain an object that would run code when loaded
- **WHEN** any Hamlet command opens it
- **THEN** the command refuses it, names the unsupported content and runs none of it

#### Scenario: An ordinary save

- **WHEN** a run with any supported learner, replay and curiosity setting resumes from its own save
- **THEN** it continues exactly as it would have without the restriction

### Requirement: A digest is described as a corruption check

Hamlet SHALL describe the digest beside a save as evidence that the file is intact, and SHALL NOT present it as evidence of where the file came from.

#### Scenario: An operator reads about resume

- **WHEN** a reference page or message mentions the digest
- **THEN** it says that the digest does not show who made the file
