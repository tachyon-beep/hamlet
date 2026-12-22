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
