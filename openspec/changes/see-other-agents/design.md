# Design

## Context

Only `engine` and `agent` are accepted as roles today. The [position publisher](../../../src/townlet/environment/token_publishers.py) has a branch for other agents that no pack can reach, and it has no world axis. Reductions exist for one agent per world ([VFS §10.2](../../../docs/architecture/VFS.md#102-primitive-and-proposed-group-extension)). [#145](https://github.com/tachyon-beep/hamlet/issues/145) asks for the self reference.

## Goals / Non-Goals

**Goals:** Sight and summaries that an author can read off the declarations.

**Non-Goals:** Messages between agents, memory of where others were, and private channels between brains.

## Decisions

### Three readers

`self`, `others` and `group:<name>`, as [VFS §11.2](../../../docs/architecture/VFS.md#112-proposed-shape) proposes. On a member of an agent group, `agent` becomes `self`, and the migration tool makes that edit. A world clock, an offer or an item has no observing self. There `agent` stays and means every agent in the world, and inspection lists each such grant, because more agents now read it.

### Writers stay as they are

The engine writes on behalf of declared rules. The roadmap mentions more kinds of writer. VFS §11.2 argues against them, and no example needs one yet.

### Reuse rows and joins

Other agents are rows of the agent type with an instance key, as [q53a](../../../docs/architecture/AGENTS.md#5-the-path-from-s1-a44-built-multiple-agents-pending) prepared for items. A flat encoder gets one block for each possible other agent, which inspection prices.

### Reductions refuse a missing empty value

The same rule as today's reductions.

## Open assumptions

None of these is decided. Each row states what this change assumes until the project owner settles it. If an assumption is wrong, change its row before the work starts.

| Question | Assumed here | What it settles |
| --- | --- | --- |
| What are the readers called? | `self`, `others` and `group:<name>` | Names only, but they appear in every pack |
| Do writers widen too? | No | The roadmap says readers and writers, and [VFS §11.2](../../../docs/architecture/VFS.md#112-proposed-shape) keeps the engine as the only writer |
| May a flat encoder see other agents? | Yes, at its cost | The alternative is to require a token-set encoder |

## Risks / Trade-offs

- [Observation grows with every agent] → Inspection reports the width per observer. Keeping only the nearest few is the author's explicit choice, and is not built here.
- [An indirect route reveals a hidden agent] → Test pairs of worlds that differ only in hidden facts, and require equal inputs and masks.
