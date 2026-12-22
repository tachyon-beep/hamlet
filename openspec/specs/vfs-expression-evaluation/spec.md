# vfs-expression-evaluation Specification

## Purpose

Authors can name and reuse a calculation without changing when it reads state, how often it samples or the cost of repeated references.

## Requirements

### Requirement: Equivalent pure reads
A named pure expression SHALL read the state visible to its consumer with the same meaning as the equivalent inline calculation under the declared type. Requiring static bounds or clock metadata SHALL NOT turn a pure read into a saved sample.

#### Scenario: Restock before a decision
- **GIVEN** stock starts at 2 with bounds 0 to 10 and a named fraction and predicate test whether it is at least half full
- **WHEN** an earlier phase sets stock to 8 and a later rule reads both named and inline forms
- **THEN** both fractions are 0.8 and both predicates select the true branch
- **AND** the same results hold after artifact reload and cache reuse

#### Scenario: Restock during the decision phase
- **WHEN** the write of 8 and the readers occur in the same simultaneous phase
- **THEN** both forms read 0.2 and select the false branch
- **AND** both read 0.8 on the next turn if stock remains 8

#### Scenario: Sequential change inside a command pipeline
- **WHEN** a pipeline reads a named fraction, commits the restock and reads it again
- **THEN** the two reads yield 0.2 and 0.8 respectively, matching direct reads at each point

#### Scenario: Missing metadata
- **WHEN** a fraction refers to unbounded stock directly or through another formula
- **THEN** compilation rejects the invalid input at its declaration and identifies the missing bounds

### Requirement: Deliberate samples retain their instant
Stored assignments, history and context-dependent profile samples SHALL retain their declared observation time. Reading a sample from a pure formula SHALL preserve the original sample and evaluate the other pure inputs at the consumer’s instant.

#### Scenario: Saved answer and lag
- **GIVEN** an earlier assignment saved false for the half-full test and the current lagged reading is 2
- **WHEN** stock rises to 8 before a later consumer
- **THEN** the saved answer stays false and the lag stays 2 until their respective updates
- **AND** the current half-full test returns true

#### Scenario: Share a draw explicitly
- **GIVEN** a named sampled rate and a pure formula multiplying current stock by that rate
- **WHEN** two readers evaluate the formula after restocking
- **THEN** they use the same stored rate with the new stock without another draw
- **AND** a separately sampled whole product retains its earlier value and independent draw sites retain their identities

#### Scenario: Unavailable tick sample
- **WHEN** an expression requires a stored result that resets before the consumer can read it
- **THEN** compilation reports the invalid lifetime and consumer instead of substituting a new sample

### Requirement: Bounded repeated work
Within one consumer on one unchanged snapshot with equivalent bindings and active rows, repeated references to the same pure calculation SHALL require work proportional to the distinct calculations and references in the authored dependency graph. Restoring a compiled experiment SHALL preserve that bound.

#### Scenario: Repeated doubling
- **GIVEN** a live input of 1 and eight named expressions each adding its predecessor to itself
- **WHEN** one rule reads the eighth value
- **THEN** the result is 256 using at most eight such additions for that evaluation
- **AND** increasing the chain by one level adds at most one further doubling, before and after reload

#### Scenario: Different subjects
- **WHEN** the same calculation runs for two different item bindings or world rows
- **THEN** each receives its own authorised values and bounds, even if both use the same variable name

### Requirement: Validity and masking survive reuse
Sharing results SHALL preserve branch semantics, per-row validity, access rights, numeric types and recipient constraints. A provably invalid effective result SHALL be refused at compilation. An invalid live result SHALL halt with the responsible source, stack and affected context.

#### Scenario: Two uses of a bad division in one consumer
- **GIVEN** the denominator starts positive and an earlier phase sets it to zero in one row
- **WHEN** a rule uses the same named quotient twice before the next profile update, ignoring one occurrence in a guarded branch and selecting the other
- **THEN** the selected invalid use fails in the correct live row in either order
- **AND** guarding both occurrences avoids a failure in that rule while a separate live profile evaluation still checks its own result

#### Scenario: An unselected branch samples
- **WHEN** an eagerly evaluated branch contains a random draw whose value is discarded
- **THEN** the draw count, draw order and next sample match the equivalent unoptimised evaluation
- **AND** a discarded domain error stays confined to its original branch and row

#### Scenario: Conditional disclosure
- **WHEN** fog maps codes 2, 5 and 8 to 9 and leaves 0 and 9 unchanged
- **THEN** the authorised reading follows that mapping, clear conditions restore the original readings and underlying state stays intact
- **AND** sharing the calculation does not publish a hidden input

#### Scenario: Invalid receiving index
- **WHEN** a transformed value of 9 reaches an active indexed read with only nine entries numbered 0 through 8
- **THEN** a statically certain invalid read fails compilation and a data-dependent invalid read stops at the offending use
- **AND** clipping a separately displayed observation cannot legitimise that index
