## ADDED Requirements

### Requirement: A compiled experiment runs on its own

Hamlet SHALL train and evaluate a level from a compiled file without its source pack, and SHALL give the results that the pack gives on the same execution profile and seed.

#### Scenario: A shared copy of Schoolyard

- **GIVEN** a compiled file and no source pack
- **WHEN** the recipient chooses a level and starts a run
- **THEN** the run starts, and its saves match those of a run from the pack

#### Scenario: No level chosen

- **WHEN** the file holds several levels and none is named
- **THEN** the refusal lists them

### Requirement: An unusable file is refused before play

Hamlet SHALL check a compiled file's version and integrity before it creates any output, and SHALL say which Hamlet version made it.

#### Scenario: Made by another version

- **WHEN** the file was compiled by a version with a different format
- **THEN** the refusal names both versions and suggests asking for the pack
- **AND** no output folder is created

### Requirement: A compiled file carries no private path

A compiled file SHALL contain no absolute path from the machine that made it.

#### Scenario: Two machines, one pack

- **WHEN** the same pack is compiled in two different folders
- **THEN** neither file contains its folder, and the experiment identities are equal

### Requirement: A run names the file it came from

A run started from a compiled file SHALL record that fact with the file's identity, and SHALL resume with the file or with a matching pack.

#### Scenario: Resume later

- **WHEN** the operator resumes with the source pack that made the file
- **THEN** the run continues after the usual identity checks
