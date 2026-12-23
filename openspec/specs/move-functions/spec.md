# move-functions Specification

## Purpose

Let an author decide, for every command, what movement really happens, so that physics and personal limits act on an agent whether or not it chose to move.

## Requirements

### Requirement: Every command attaches exactly one move function

In a pack with space, each command in the composed action vocabulary SHALL have exactly one attached move function, including commands that do not move and commands a level disables. The function SHALL take one vector and return one vector of the stratum's rank. Hamlet SHALL refuse a missing or repeated attachment and SHALL NOT supply a function of its own.

#### Scenario: A command is left out

- **WHEN** a pack attaches functions to its four moves and `INTERACT` and omits `WAIT`
- **THEN** compilation fails, names `WAIT` and shows the attachment to add

#### Scenario: A command is attached twice

- **WHEN** `UP` appears in two attachments, or once by name and once under `all`
- **THEN** compilation fails and shows both attachments

#### Scenario: One level has different physics

- **GIVEN** a pack default attachment and a level that declares its own
- **WHEN** both levels compile
- **THEN** that level uses only its own declaration and the other level uses the pack default

#### Scenario: A pack with no space

- **WHEN** an aspatial pack declares no attachments
- **THEN** it compiles and runs no movement work
- **AND** an aspatial pack that declares attachments is refused at the declaration

### Requirement: Starters carry the standard function

Every starter for a pack with space SHALL declare a standard function that returns its input, and SHALL attach it to every command as ordinary declarations. A pack that attaches the standard function throughout SHALL reach the same positions, bit for bit, as it did before move functions existed. The two ends of a wrapped continuous axis count as one position.

#### Scenario: Existing packs keep their paths

- **GIVEN** a grid pack and a continuous pack, each with the standard function on every command
- **WHEN** each runs the same recorded actions from the same seeds as the revision before this change
- **THEN** every position, velocity reading, legal mask and reward is identical

### Requirement: The function decides the real move

On each tick, for each live agent, Hamlet SHALL call the function attached to the chosen command once, with the command's own vector, and SHALL give the returned vector to Strata. The vector SHALL be zero for a command that does not move. The function SHALL read state committed before movement, and its writes SHALL be visible to every later step of the tick.

#### Scenario: Waiting in mid-air

- **GIVEN** a side-view grid with eight rows, gravity of one cell per tick each tick, and an agent at row 0 with no fall speed
- **WHEN** the agent waits for three ticks
- **THEN** it is at rows 1, 3 and 6

#### Scenario: Recording the unmodified move

- **GIVEN** an attached function that calls a recorder on its input and then applies wind of (0, 1)
- **WHEN** the agent chooses `RIGHT`
- **THEN** the recorder's variable holds (1, 0) and Strata receives (1, 1)

#### Scenario: Finished worlds stay still

- **WHEN** one world has ended and its neighbour continues
- **THEN** no move function runs for the ended world, and the neighbour's result is the same as when it runs alone

### Requirement: A second hook sees the result

Each attachment SHALL declare an after-move function or an explicit null. The after-move function SHALL run once after Strata resolves the move, SHALL receive the asked, decided and travelled vectors, and SHALL be able to write but not to change the move.

#### Scenario: Landing

- **GIVEN** the falling agent at row 6 with fall speed 3, and an after-move function that clears the fall speed when the agent travels less than was decided
- **WHEN** the agent waits once more
- **THEN** the decided move is 4 rows, the travelled move is 1 row, the agent is at row 7 and its fall speed is 0

#### Scenario: Omitted after-move

- **WHEN** an attachment leaves out the after-move field
- **THEN** compilation fails and states that an explicit null means none

### Requirement: Legality follows the asked move

Legal movement choices SHALL depend on the command's own vector and the agent's position, and SHALL NOT depend on what the attached function would return. No move function SHALL run while legal choices are computed.

#### Scenario: Hidden wind stays hidden

- **GIVEN** two worlds that differ only in a wind value the brain cannot see
- **WHEN** the legal choices are computed from the same position
- **THEN** the masks are identical and no function has written anything

### Requirement: Choosing to move and being moved stay distinct

`acted_movement()` SHALL be true only where the agent chose a movement command, whatever distance it travelled. An author SHALL be able to charge for travelled distance through ordinary declarations.

#### Scenario: Pushed while waiting

- **GIVEN** a rule that charges energy when `acted_movement()` holds
- **WHEN** wind carries a waiting agent two cells
- **THEN** that rule charges nothing, and a rule over the recorded travelled distance can charge for two cells

### Requirement: Interactions use the resolved position

Reach for an interaction SHALL be judged at the position Strata resolved in the same tick, and an interrupted commitment SHALL follow the existing interruption rules.

#### Scenario: Blown off the job

- **GIVEN** a worker one tick into a three-tick job
- **WHEN** the worker chooses `INTERACT` and wind carries them out of reach
- **THEN** no interaction resolves and the job reads as interrupted

### Requirement: Attached functions are visible and identified

Inspection SHALL show, for each command, the attached functions, the functions they call, and every variable they read and write. A change to what an attached function does SHALL change the compiled identity and refuse resume from the earlier one. Fresh compilation, a cache hit and a reload SHALL give the same movement.

#### Scenario: Gravity changes

- **WHEN** two packs differ only in how strongly an attached function pulls
- **THEN** their identities differ, a run from one cannot resume under the other, and inspection names the function

### Requirement: Work grows with functions, not worlds

Hamlet SHALL evaluate each distinct attached function at most once per tick for the whole batch. A function that returns its input unchanged SHALL add no evaluation to a tick.

#### Scenario: Many commands share one function

- **WHEN** a pack with sixteen movement commands attaches one function to all of them and runs one world, then sixty-four
- **THEN** each tick makes one evaluation of that function in both runs
