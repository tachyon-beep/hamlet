# spawn-attempts Specification

## Purpose

Let authors predict when an appearance rule can act, which worlds it can affect and which random choices it consumes. The interval and single-candidate rules below specify the current declaration forms. Under the [VFS authoring requirements](../../../docs/design/worlds.md#authoring-retries-and-placement-candidates), authors must be able to define both policies independently through expressions.

## Requirements

### Requirement: Only attempted worlds consult the predicate

For each rule and tick, Hamlet SHALL restrict the observable results and domain errors of `when` to worlds that actually reach that check. The rule SHALL preserve transition-entry participation, per-world ordering and draw ownership across batching, reordering, deferred initial batches, scripts and scheduled replacements.

#### Scenario: A live neighbour is due later

- **GIVEN** two live worlds A and B with a valid predicate input in A and an invalid divisor in B
- **WHEN** only A reaches the predicate
- **THEN** A has the same result and subsequent draws as in isolation and B raises no error from this use
- **AND** when B reaches the predicate with that invalid input it fails with the rule, world and tick, even if another row was checked first

#### Scenario: A gate excludes an attempt

- **WHEN** a world is waiting for its window, has no script event due or loses its probability draw
- **THEN** a predicate error in that world has no effect on a neighbour making an attempt
- **AND** each due script entry is consumed once in order and a refused entry is dropped

#### Scenario: A world stops during the transition

- **WHEN** a participating world reaches a stop on the same transition as a due replacement
- **THEN** it retains its scheduled participation on that transition and a world already inactive on entry remains frozen

### Requirement: Periodic retries retain their interval

For the existing periodic declaration, a replacement refused by its predicate, cooldown, placement or capacity SHALL remain pending for the next declared interval. A new departure can supersede that deadline and an exhausted cumulative limit ends the request.

#### Scenario: A cooldown ends between scheduled attempts

- **GIVEN** a period of five, a departure at tick 0 and a cooldown ending at tick 7
- **WHEN** tick 5 refuses the attempt
- **THEN** the next attempt is due at 10 and ticks 6 through 9 consume no attempt or placement draws for this rule
- **AND** a false predicate, full group or unavailable fixed or grid placement at tick 5 gives the same deadline

#### Scenario: A rejected initial batch differs from a deferred batch

- **GIVEN** a batch of three with a five-tick period and a predicate that first holds on tick 7
- **WHEN** the predicate rejects the initial batch at reset and the replacement at tick 5
- **THEN** one eligible replacement is attempted at tick 10
- **AND** a separate rule that defers its initial batch until a window opens at tick 10 still requests three then

#### Scenario: A deferred window opens early

- **GIVEN** an initial batch of three deferred to a window from tick 5 through tick 9
- **WHEN** its predicate first holds on tick 7
- **THEN** the batch still requests three at tick 7 and leaves no further deferred request
- **AND** if the predicate stays false until closure the batch expires unplaced

#### Scenario: Two departures share a timer

- **WHEN** two objects of a type with period five depart at ticks 1 and 3 in the same world
- **THEN** the current shared schedule is due once at 8 and has no remaining attempt at 6
- **AND** a different world's deadline is unchanged

### Requirement: Initial batches and replacements have independent quantities

The current initial count SHALL govern only the initial batch, including a deferred one. One scheduled replacement reaching random placement SHALL request one candidate. At equivalent state and draw positions, candidate selection, refusal counts and draws SHALL be independent of the initial count. A cumulative success limit SHALL stop further attempts before any predicate or draw for those attempts.

#### Scenario: A command creates the first object

- **GIVEN** an initial quantity of zero with a periodic schedule
- **WHEN** the world starts
- **THEN** no initial object, predicate check, draw or replacement request arises from that empty batch
- **AND** if a command later creates an object and it departs, an eligible replacement is due one period after departure

#### Scenario: A single replacement after different initial batches

- **GIVEN** initial quantities of one and three in otherwise matched worlds brought to the same replacement state and draw positions
- **WHEN** a due replacement requests random placement with the same full group
- **THEN** each makes one candidate request, records one group refusal and leaves the same next draw
- **AND** if capacity is available, each admits at most one replacement

#### Scenario: One replacement can search several fixed positions

- **GIVEN** a fixed placement list whose first cell is occupied and whose second cell is free
- **WHEN** a single replacement reaches placement with sufficient capacity
- **THEN** it uses the second cell under the declared ordering
- **AND** the single random candidate rule does not truncate the fixed search

#### Scenario: Successes exhaust the rule

- **WHEN** a rule with a pending timer has reached its cumulative success limit
- **THEN** it spends no further probability, predicate, placement or retry work for that request and admits no further object
- **AND** refused requests do not increase its successful count
- **AND** a subsequent departure consumes no new delay draw, including for a normal schedule

#### Scenario: The last success occurs inside a batch

- **GIVEN** a random initial batch of three with one success left under its cumulative limit
- **WHEN** the first candidate succeeds at reset or at a deferred opening
- **THEN** the next draw matches a single-candidate batch starting from the same state
- **AND** a scripted rule that exhausts its own limit consumes later entries without further predicates or placements

#### Scenario: A scheduled replacement could reach an isolated cell

- **WHEN** an initially empty rule can replace a command-created object in an unreachable pocket forbidden by the declared geometry
- **THEN** compilation and artifact loading enforce the same placement restriction as for a nonempty rule
- **AND** a genuinely inert zero-count rule stays admissible and a script with zero initial quantity retains its own event list

### Requirement: Poisson admission follows the declared rate

Each live, due, uncapped Poisson replacement SHALL consume one world-local admission draw in [0, 1) and admit only if the draw is strictly below `1 − exp(−rate)`. The implementation SHALL document draw and probability precision, preserving representable small probabilities and near-certain refusals. Initial batches SHALL consume no Poisson admission draw.

#### Scenario: A near-certain draw still fails

- **GIVEN** rate 10 and an admission probability of approximately 0.9999546
- **WHEN** the next draw is 0.99999
- **THEN** the attempt is refused before placement and the next eligible tick has a fresh draw
- **AND** a draw of 0.9999 passes the probability gate, leaving the other checks in force

#### Scenario: A very small positive rate

- **WHEN** a representable rate of 0.00000001 is used with an admission draw of zero
- **THEN** the probability is positive and the gate passes
- **AND** an unrelated world retains its draw sequence

#### Scenario: The threshold is exactly representable

- **WHEN** a draw equals the computed probability
- **THEN** the gate refuses the request
- **AND** when a different rate produces a probability rounded to one, the gate still consumes one admission draw
