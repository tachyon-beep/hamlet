# loop-agent-rows Specification

## Purpose

Keep an experiment's meaning independent of how many worlds share its batch when a loop names an agent.

## Requirements

### Requirement: A loop names only its own world's agents

Hamlet SHALL accept an agent row expression as a `for_each` source only when it provably names an agent of its own world or null, by the rule that governs writes to an `agent_ref`. It SHALL refuse every other agent row expression at the loop's own location, on compilation and when an artifact is loaded, whether or not a level enables the program. The runtime refusal of another world's row SHALL remain.

#### Scenario: A number as an agent row

- **WHEN** a loop's source is a literal, a numeric member, arithmetic on a reference or a random draw
- **THEN** compilation refuses it at the loop, names the expression and points to `agent_ref` and `all_agents`

#### Scenario: A reference to the world's own agent

- **GIVEN** an `agent_ref` that each world binds to its own agent
- **WHEN** worlds run alone and beside one another
- **THEN** each loop visits only its own world's agent and the results are identical

#### Scenario: A choice between references

- **WHEN** a loop's source chooses between two `agent_ref` values
- **THEN** it compiles, and refuses if either choice is a number

### Requirement: A null reference selects nobody

A loop over a null `agent_ref` SHALL visit no agent, run no body command and let the program continue. It SHALL still be charged as one dispatched command.

#### Scenario: One world's reference is unset

- **GIVEN** two worlds, of which only the second has bound its `agent_ref`
- **WHEN** both run the loop
- **THEN** the first world's body does not run, its later commands do, and the second world's loop visits its own agent
