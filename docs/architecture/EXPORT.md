# Taking a trained model out of Hamlet: the contract and what a guide needs

Document date: 2026-12-11, updated 2026-12-13 for main 00f971ec.
Status: Decided design. Rulings are John's, 11-13 Dec 2026, numbered as in
[OPEN_QUESTIONS](OPEN_QUESTIONS.md) (decisions log: [CHANGES](CHANGES.md)).
New, deliberately short document.

File:line evidence cites main 07b865072 (11 Dec) unless it names 00f971ec. *Landed since*
notes mark what PRs #121-#125 changed on 12-13 Dec; where a note and older text disagree,
the note is current.

## Scope

John's second use case (11 Dec 2026): a professional developer makes "the lightest possible
version of Stellaris" in Hamlet, pre-trains a model, and when it is ready plugs it into the real
game for further training. His scope ruling: "we're not going to lean super hard into it besides
providing a guide"; "a professional dev would know how to do that, they just want to rapidly
prototype".

So Hamlet does **not** build an integration layer, a game SDK or a serving runtime for other
engines. It owes the developer three things: a stable, documented observation and action contract;
a way to get the trained network out; and a guide that connects the two. This document says what
exists for each and what the guide would need.

## Status

| Piece | Status | Evidence |
| --- | --- | --- |
| Observation as typed tokens with a fixed payload width per type | Built | `universe/dto/token_spec.py:667-687` (`TokenTypeSchema`), closed type roster |
| Per-level token layout: `row_layout()`, `total_dims`, `census` | Built | `universe/dto/token_spec.py:861-915` |
| Transfer identity: `token_type_schema_hash`, equal across every compilable shipped level | Built | `universe/compiler.py:530`; docs/vision.md ("The token observation transfers across worlds"). *Landed since (#121, 00f971ec):* the hash moved to `1bfd0b775e0034eb` (meter token deleted, `structure` token added), equal on all 77 compilable levels; computed at `universe/compiler.py:536`. *Not built yet: `structure` publishes one slot per blocked cell with no cap, against q30 (one token per blocked region, capped); the next schema move changes it, and the hash with it* |
| Token identity per level: twin rule and run-record stamps (`history_only`, `sums_only`) | Built (#121) | 00f971ec: `universe/compilers/observation.py:240-292`; stamps recorded in run records and recomputed on load |
| Learned identity keyed by declaration; traits as shared learned vectors | Built (#121) | 00f971ec: `identity_table_keys` (`universe/dto/token_spec.py:1989-1993`), `agent/networks.py:134-169`; transfer carries table rows by identity key and trait vectors by name (`training/transfer.py:348-356`) |
| Action vocabulary with a fixed ordering contract (movement, INTERACT, custom, item actions) | Built | STRATA.md §6 |
| Weight transfer between Hamlet levels | Built, reachable only from tests | `training/transfer.py:349` (`transfer_artifact`); BAC.md §2.10. *Landed since (#124, 00f971ec):* transfer names its level, and the receiving brain must be the level's own (`brain_hash` check, `training/transfer.py:338`; `transfer_artifact` at `:363`) |
| Export of a trained network for use outside Hamlet | Not built | no export path in `src/townlet` |
| A written observation contract (beyond the August design note) | Not built | `docs/design/2026-08-22-token-observation-representation-design.md` is the only prose; `token_spec.py` is 2,229 lines (2,166 at 00f971ec) |
| The guide | Not written | |

## The contract an outside game must meet

To run a Hamlet-trained network, the game must produce the observation and consume the action
exactly as the compiled level declares them. In outline (VFS.md §5 and STRATA.md §6-7 hold the
detail):

1. **Observation.** For each decision, a set of token rows per type, each row led by its presence
   feature, followed by the type's payload features in the declared order, normalised as each
   exposed variable declares. Absent entities are rows with presence 0, not missing rows. Width
   and row layout come from the compiled `TokenSpec`, never from a document.
2. **Action.** One index into the level's action vocabulary, in the vocabulary's fixed order,
   with a legality mask computed the way the level's `available_when` declares.
3. **Cadence.** One decision per tick as Hamlet defines a tick; recurrent brains carry their
   hidden state across ticks and reset it at episode start.
4. **Identity.** The game's observation must match the `token_type_schema_hash` (token-set
   encoders, which transfer by type) or the exact layout (flat encoders).

> **Draft addition (Gemini follow-up, 12 Dec 2026; not yet seen by John): a limit on "pre-train
> small, then plug into the real game".** Today a token model is shaped by the compiled counts of
> the prototype. Learned slot embeddings are sized by compiled capacity
> (`agent/networks.py:137-140`), and an item's owner position is normalised by capacity
> (`token_spec.py:1211`), so a model trained with 4 agents and 10 items will not fit a game with
> 40 agents and 200 items. The token input buffers are also not in the state dict
> (`agent/token_input.py:46-48`, `persistent=False`); they are rebuilt from the `TokenSpec`, so an
> export must ship the spec, which the proposed manifest below already does.
>
> John's entity-keyed slot identity ruling (VFS.md §5.1) covers part of this: identity for named
> entities (a variable, an affordance, an effect) is keyed by what the entity is, not by its slot,
> so it survives a change in slot count, and designer-declared traits give an entity the bigger
> game adds a description to start from. It leaves the part tied to instance counts. John's
> join-key ruling (VFS.md §9.2) keeps that part: an item's link to its owner goes through
> `owner_slot`, which is normalised by capacity, and agents have no key while each world holds
> one agent. So moving a model from a small prototype to a game with more agents or items stays a
> known limit for now.
>
> *Landed since (#121, 00f971ec):* `slot_identity: learned` is now keyed by the declaration it
> binds: the table has one row per distinct identity key, and every slot of one item-profile
> variable shares its row (`identity_table_keys`, `universe/dto/token_spec.py:1989-1993`;
> `agent/networks.py:134-144`), so that table no longer grows with slot count. Traits are learned
> vectors shared by everything that carries them, and transfer carries table rows by key and
> traits by name. Two parts still tie a model to instance counts: an item row's `owner_slot` is
> normalised by capacity (`universe/dto/token_spec.py:1190` at 00f971ec), and the token input
> buffers are still rebuilt from the spec (`agent/token_input.py:46-48`, `persistent=False`).
>
> *Not built yet (q53a):* the join this relies on has a defect in its premise. The `item` token's
> `owner_slot` is the holder's inventory slot (-1 on the ground), while the item's
> `variable_element` rows carry the item's own slot, so a set brain cannot join a ground item's
> rows to its token. Ruled 13 Dec (option a): the item token gets its own slot field beside the
> holder's slot. The manifest proposed below must carry both fields once that lands.

The vision's claim that fidelity lives below this interface ("a policy trained on a coarse world
should drop into a higher-fidelity one that exposes the same telemetry", docs/vision.md) is a
design intent. Nothing has measured it.

## What the guide would need (target, not built)

> **Proposal (not ruled, except the checks, q36 below):** keep it to these pieces.
>
> - **An `export` command** that writes a trained network plus a manifest: the level's
>   `TokenSpec` (types, payload feature names and order, capacities, normalisation per exposed
>   variable), the action vocabulary in order, the brain declaration, and the identity hashes.
>   A plain format a developer can load without Hamlet (for example a state dict plus JSON, or
>   an ONNX graph) is the developer's choice to make easy, not Hamlet's to wrap.
> - **A written observation contract**: one page generated from, or checked against,
>   `token_spec.py`, so it cannot drift.
> - **The guide itself**: how to build the token rows from game state, how to map actions, how to
>   continue training outside Hamlet (the learner declaration says what the network was trained
>   with), and what breaks when the game's world differs from the prototype.

> **Open question for John:** should export reuse the transfer path's checks
> (`training/transfer.py`), so a model leaves Hamlet with the same identity guarantees it has
> inside, or be a plain dump?

> **John's ruling (12 Dec 2026, CHANGES.md q36):** Export reuses the transfer path's checks, so a model leaves Hamlet with the same identity guarantees; a command for `transfer_artifact` can wait.
> *Not built yet: there is no model export at 00f971ec; `training/transfer.py` holds the checks
> to reuse (identity, `brain_hash` and head semantics, `:327-342`).* The rest of the proposal above
> (which pieces the guide has) is not ruled.

> **Open question for John:** should `transfer_artifact` get a command so transfer between
> Hamlet levels is usable without tests? It is the natural first half of "pre-train small, then
> train big".

> **John's ruling (12 Dec 2026, CHANGES.md q36):** a command for `transfer_artifact` can wait.

## Related

- VFS.md §5: the observation ABI
- STRATA.md §6-7: the action and observation seams
- BAC.md §2.10, §5: transfer and token observations
- EXPERIMENTS.md §1: the three users
