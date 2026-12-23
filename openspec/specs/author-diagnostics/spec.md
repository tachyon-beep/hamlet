# author-diagnostics Specification

## Purpose

Authors can identify and correct invalid settings and see predictable consequences before a trainer commits work.

## Requirements

### Requirement: Consistent input validation
The public schema, authoring tools, pack compiler and applicable launch overrides SHALL agree on integer types and valid ranges for seeds, world counts, episode counts and time limits. Refusals SHALL identify the offending field, source and expected value.

#### Scenario: A Boolean looks like an integer
- **WHEN** the author supplies true or false in any of these integer fields
- **THEN** validation refuses it at that field without coercion to an integer
- **AND** an admissible integer such as zero for a seed still compiles

#### Scenario: Two errors on the same line
- **WHEN** seed and world count are both negative on one YAML line
- **THEN** the two diagnostics carry distinct machine-readable field paths, source locations and correction guidance

### Requirement: Accountable behavioural settings
The compiler SHALL refuse a behavioural declaration that has no supported consumer or lacks a required choice. A value supplied by a visible derivation SHALL be traceable to its inputs. Identity and descriptive metadata SHALL be distinguished from behavioural options.

#### Scenario: A field is accepted but has no effect
- **WHEN** an author requests an unsupported behavioural option that would otherwise be ignored
- **THEN** compilation refuses that field with a reason and a supported alternative when available

#### Scenario: Infrequent behaviour is still supported
- **WHEN** a valid condition never fires in a short sample or a declared field serves only its documented metadata purpose
- **THEN** the compiler does not diagnose an ignored behavioural option on that evidence

### Requirement: Timely and attributable advisories
Hamlet SHALL surface declaration-derived clipping, indistinguishable item types and identifiable resource risks during compilation and in the selected trainer preflight after overrides. Human and structured results SHALL agree across fresh and reused products. Valid expensive or deliberately ambiguous experiments SHALL remain runnable within actual limits.

#### Scenario: Clipped balance
- **GIVEN** a balance bounded from 0 to 100 with a clipped observation range ending at 50
- **WHEN** the author compiles and another operator launches the level from a cache hit
- **THEN** both learn that 50 and 90 publish the same maximum and which field controls that effect
- **AND** the warning is available before training changes run data, even if a sample never earned 50

#### Scenario: Indistinguishable items
- **WHEN** two item types have different effects but identical available identifying observations
- **THEN** the advisory identifies the affected types, level and ambiguity without inventing a distinguishing input

#### Scenario: A costly configuration
- **WHEN** the declared shape makes the cost of a large token roster or repeated storage predictable
- **THEN** preflight shows the responsible dimensions, expected work or storage with units and any applicable bound
- **AND** a refusal identifies the exceeded technical or explicit budget limit

#### Scenario: Sampled suspicions
- **WHEN** a sampled check finds indistinguishable actions or no observed terminal
- **THEN** it reports the level, seed and sample size and qualifies the finding as sample-dependent
- **AND** the result alone cannot invalidate the declarations

### Requirement: A clock needs a stratum that keeps time

Hamlet SHALL refuse a level that activates its clock on a stratum whose temporal support is disabled, and SHALL name both settings.

#### Scenario: Two switches disagree

- **GIVEN** a stratum with `temporal_support: disabled`
- **WHEN** a level declares `active_temporal: true` and `day_length: 24`
- **THEN** compilation refuses it at `active_temporal`
- **AND** no report states a number of ticks per day

### Requirement: Every refusal keeps its place

Hamlet SHALL report a refusal inside an authored function with the same code, file, line and advice as the same mistake written inline.

#### Scenario: A fraction of something unbounded

- **WHEN** an authored function returns `fraction(0.5)`
- **THEN** the author sees the fraction diagnostic at that line of the function
- **AND** the report is not an unclassified error at the pack folder

### Requirement: Layer settings need a layer

Hamlet SHALL refuse activation, normalisation and dropout on a `q` head or flat encoder with no hidden layers, and SHALL require all three when hidden layers are declared.

#### Scenario: A direct head

- **WHEN** a `q` head declares `hidden: []` with `dropout: 0.1`
- **THEN** compilation refuses `dropout` and says that no layer would use it

#### Scenario: A head with layers

- **WHEN** a `q` head declares `hidden: [64]` without `activation`
- **THEN** compilation asks for it at that head

#### Scenario: Two spellings of one network

- **WHEN** two packs describe the same network with no hidden layers
- **THEN** their brain identities are equal
