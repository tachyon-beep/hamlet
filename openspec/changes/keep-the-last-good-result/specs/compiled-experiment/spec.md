## ADDED Requirements

### Requirement: Clean-up cannot undo a success

Once a new artifact is published, Hamlet SHALL report the compile as successful. A failure to remove an older artifact SHALL be a separate warning that names the file.

#### Scenario: Two compiles at once

- **WHEN** another process has already removed the old artifact
- **THEN** the compile succeeds and exits with status 0

#### Scenario: An old file that cannot be removed

- **WHEN** the old artifact is protected
- **THEN** the compile succeeds and a warning names that file
- **AND** inspecting the pack still reads the new artifact
