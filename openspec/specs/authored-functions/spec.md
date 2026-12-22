# authored-functions Specification

## Purpose

Let an author name a calculation or a small sequence of writes once in VFS, call it by name and see everything it can change.

## Requirements

### Requirement: Functions are declared with typed parameters

A pack SHALL be able to declare a named function with typed parameters, local names and either one typed result or none. Hamlet SHALL check each call's arguments and result on compilation. Parameters and local names SHALL belong to the function and SHALL NOT replace or capture a variable or a caller's name.

#### Scenario: Two callers pass their own values

- **GIVEN** a pure function `in_window(phase, start, length, period)`
- **WHEN** a rule and an availability condition call it with different starts
- **THEN** each call uses its own arguments and both match the same expression written out by hand

#### Scenario: Wrong argument type

- **WHEN** a call passes a number where the function declares a vector
- **THEN** compilation fails at the call and names the function, the parameter and both types

#### Scenario: A parameter named like a variable

- **WHEN** a function declares a parameter whose name is already a variable in the pack
- **THEN** compilation fails and names both declarations

### Requirement: Statements run in order

The statements of a function body SHALL run in the order written, and each statement SHALL see the writes made by the statements before it, including writes made by a function it called.

#### Scenario: Read after write

- **GIVEN** a function that adds 1 to `fall_speed` and then returns `move + vector(0.0, fall_speed)`
- **WHEN** it runs with `fall_speed` at 0 and a zero move
- **THEN** it returns (0, 1) and `fall_speed` is 1

### Requirement: Writes cannot hide

A function SHALL declare every variable it can write, including those written by any function it calls. Hamlet SHALL refuse a declared set that differs from the actual set and SHALL show the call path to the write. A function that writes SHALL be callable only as the whole of a statement in another function that writes, or as an attached hook. A function that declares no writes SHALL be callable from any expression in which its own body would be legal.

#### Scenario: A helper starts writing something new

- **GIVEN** `my_move` lists `fall_speed` because it calls `fall`
- **WHEN** `fall` is edited to write `bruises` as well
- **THEN** compilation fails at `my_move` and shows the path from `my_move` through `fall` to `bruises`

#### Scenario: A write inside a condition

- **WHEN** an action's `when`, a rule condition or a reward term calls a function that writes
- **THEN** compilation fails at that call and names the write

#### Scenario: A pure helper in several places

- **WHEN** a rule, a drive term and a move function each call one pure function
- **THEN** each reads the inputs available at its own point in the step, and a call that needs an input its context lacks is refused at that call

### Requirement: Functions always finish

Hamlet SHALL refuse direct and indirect recursion. A function body SHALL contain no loop, random draw, delayed work, item command or effect command.

#### Scenario: Two functions call each other

- **WHEN** `drag` calls `lift` and `lift` calls `drag`
- **THEN** compilation fails and shows the cycle

#### Scenario: A random gust

- **GIVEN** a pack that declares a wind draw as an expression variable
- **WHEN** two helpers read that variable on the same tick
- **THEN** both see the same value, and adding a third reader changes no other draw

### Requirement: Vector values

The expression language SHALL construct a vector from numbers, add and subtract vectors of one width, multiply and divide a vector by a number, negate a vector and round each element down, up or to the nearest whole number. It SHALL refuse a product of two vectors and any mismatch of widths. A function SHALL be able to store a live vector in an agent member of the same width.

#### Scenario: The standard move times one

- **WHEN** a function returns `move * 1.0`
- **THEN** the result equals `move` bit for bit

#### Scenario: Mismatched widths

- **WHEN** a pack on a two-axis stratum adds `vector(1.0, 0.0, 0.0)` to a move
- **THEN** compilation fails and names both widths

### Requirement: A call means its expansion

A pack that calls a function and a pack with the same calculation written out by hand SHALL produce the same results. Moving or renaming a function without changing what it does SHALL leave the compiled identity unchanged. Inspection SHALL show the expansion with the location of each function.

#### Scenario: Rename a helper

- **WHEN** the author renames `fall` and updates its callers
- **THEN** the compiled identity is unchanged and diagnostics point to the new name
