# Primitives and templates: the language and its standard library

Written 11 December 2026. Updated 20 December for the 0.2.1 collection design.
Status: Decided design. Rulings are John's, 11-13 Dec 2026, numbered as in
[OPEN_QUESTIONS](OPEN_QUESTIONS.md) (decisions log: [CHANGES](CHANGES.md)).
New document. §1 records John's words (11-12 Dec 2026). Decided since: the primitive test (q10),
the object array as a group member (q11), bars as a template over rules (q12), the affordance as
a template with multi-tick progress as its primitive part (q13), the template properties and
molecules (12 Dec), the `std/` library and pack-local templates (q14), molecules of molecules
(q60) and libraries usable outside their pack (q61). What no ruling covers (the rest of §3's
verdict column, the first templates in §4.1, listing) stays a **proposal**. None of the template
layer is built.

File:line evidence cites main 07b865072 (11 Dec) unless it names 00f971ec. *Landed since* notes
mark what PRs #121-#125 changed on 12-13 Dec; where a note and older text disagree, the note is
current.

---

## 1. What John has ruled

From the conversation on 11 Dec 2026, in his words:

- This is "where we start to go 'what's a primitive', 'what's a collection of primitives we
  should template for them' and so on".
- "We don't want an 'inventory system' inside our core code, but we might provide a templated
  one."
- "Items is fine: they're entities in the system. But the concept of an object having 'a
  collection of items' is not the same."
- "Object and object array = primitive. The concept of having an object array as an inventory,
  drop and pick-up commands, weight, splitting stacks and so forth are all 'value add'."
- The analogy is original C: the language and bare-bones libraries came first, "but 20 years
  later you're going why does `#include <String.h>` have a capital".

So the core is a small language of primitives; conveniences built from them are a library on top;
and the library's names and shape are hard to fix once people depend on them.

On 12 Dec 2026 he added, in his words (spelling tidied):

- Inventory as a whole ("the whole array + ownership + stacks and splits + sorting + item commands
  and so forth") is "either a template or a compound primitive (we need a better name, I'm thinking
  molecule vs atomic) - the idea being that its still low level but its a 'precompiled library' of
  primitives we made for a specific purpose (and anyone else can make their own libraries too)".
- "A molecule can only ever be made of atoms - e.g. the system only ever supports primitives, its
  nocode end to end from the users perspective ... if they can't do something that's a gap in our
  primitive library (or they lack imagination)."
- "They are writing libraries of primitives, they aren't writing native python."
- "The libraries would likely be either yaml defining relationships between primitives or some
  other similar sort of markup that gets compiled into something actually fast."

**Atom** and **molecule** are John's proposed names for primitive and template, not yet settled
("we need a better name"). These documents keep "primitive" and "template" until he picks.

## 2. What a primitive is

> **Proposal, decided (q10, and the molecule ruling below):** a primitive is a concept the compiler or runtime must know about
> because it has its own semantics (storage shape, timing, legality, randomness or identity),
> and that cannot be written by composing other primitives without changing what it means.
> Anything that can be written as a composition is a template, even if it is common.

Two tests follow from that:

1. **Would the compiler need new code to support it?** If an idea can be lowered entirely into
   existing declarations, it is a template.
2. **Does it widen what a pack can mean, or only shorten what a pack must say?** Widening is a
   primitive; shortening is a template.

**Authoring test, 20 December 2026.** Start with what the author wants to express.
Write the smallest faithful pack. Change its policy and try the same operations
in a second setting. Neither exercise should require Python, changes to the engine,
or special names. If an author needs code, has to duplicate a rule for each
instance, or cannot run a faithful composition efficiently, investigate the gap.
First check whether the compiler can optimise the existing composition. Where
semantics are missing, add the smallest reusable operation that supplies them.

For example, a collection can index objects that stay where they are. An
inventory can also attach each member to the actor so it moves with them.
Conflating membership with location would make the first policy impossible.
The [editable examples](../../examples/collections/README.md) use the same
world with no collection, a satchel and a watchlist. They are ordinary pack
files. The versioned import and expansion mechanism in §4 remains a design.

> **John's ruling (12 Dec 2026, molecules):** a template (John's proposed name: a **molecule**)
> is made only of primitives (**atoms**) and adds no behaviour of its own. Users can write their
> own libraries of molecules, as YAML or similar markup that defines relationships between
> primitives, but never native Python, so Hamlet stays no-code end to end. Anything a user
> cannot build from atoms is a gap in the primitive library, to be filled by a new primitive
> that passes the test above. The markup is compiled into something fast, so speed is never a
> reason to make a molecule into an atom. This is the primitive test (q10) applied to users:
> an idea is an atom only if it needs its own compiler semantics; everything else is a molecule,
> whoever writes it.

## 3. A candidate catalogue of primitives

> **Proposal (not decided, except where a ruling below covers a row: q11 object array, q12 bars,
> q13 affordance):** the table sorts today's surface (and the planned pieces) by the tests in §2.
> The status column says what is built; the verdict column is the proposal.

| Area | Concept | Built today | Proposed verdict |
| --- | --- | --- | --- |
| Space | stratum family, topology, boundary, distance (STRATA.md) | Built | Primitive |
| Space | arena: extent, walls, zones, placement (STRATA.md §2) | Built | Primitive |
| State | variable: type, bounds, scope, lifetime, access, exposure, normalisation (VFS.md §3) | Built | Primitive |
| State | Instanced group with fixed capacity ([VFS §9](VFS.md#9-variable-groups-and-instancing)) | Built in A44. One agent per world. | Primitive |
| State | **Object** (a group instance) and **object array** (a bounded collection) | A44 implements named, bounded collections of item references on agents, affordances and items. See [VFS §9](VFS.md#9-variable-groups-and-instancing). | **Primitive (John's ruling)** |
| State | Item group and matching behaviour in `items` | Built in A44 | Core |
| Expressions | operators, functions, domain errors (VFS.md §7) | Built | Primitive |
| Expressions | reductions with `where:` and `empty:` (VFS.md §10) | Built in 0.2.1 for the world's one agent. Filtering across named groups and object arrays remains pending (q27). | Primitive |
| Change | action writes, legality (`available_when`), named rule phases (UAC.md §4.4-4.5) | Built | Primitive |
| Change | timed effects with scope and budget (UAC.md §5) | Built | Primitive (timing and budget need runtime support) |
| Change | affordance: a brainless group an agent acts on, with multi-tick progress (UAC.md §4.6; its costs became `requires` conjuncts and commands in #121) | Built | Template, with multi-tick progress the primitive part (q13) |
| Endings | terminals, success and failure (UAC.md §4.7) | Built | Primitive |
| Reward | drive terms: step, terminal, potential, intrinsic (UAC.md §4.8) | Built | Primitive |
| Mind | brain slots, learner (BAC.md §2) | Built | Primitive |
| Mind | bindings of brains to agents (AGENTS.md §4) | Target | Primitive |
| Experiment | [Episode measures](../config-schemas/measures.md) (EXPERIMENTS.md §3) | Built in 0.2.1 | Primitive |
| Experiment | evolution operators (EXPERIMENTS.md §6) | Target, not decided | Primitive (users can't write Python, so the box must hold them) |

These examples show which parts of each concept an author can already compose.

| Concept | Where it lives today | What it would be built from |
| --- | --- | --- |
| **Inventory** with pickup, use and drop | [Pack declarations](../config-schemas/items.md#inventory-management) select objects, name programs, check predicates and state what changes. | A collection, selection, membership edits, spatial placement, ordinary writes and optional removal. No verb or member name is reserved for inventory. |
| **Needs with decay** (the bars vocabulary: per-move and per-interact rates, `recovery`, `lethal_*` bounds, cascades that fire below a threshold) | `config/bars_v2_config.py`; cascades and modulations lowered in `vfs/vtc.py`. *Landed since (#121):* the `bars` family is deleted from core (`universe/declarations.py:23-29`, 00f971ec); packs write the rates and cascades as `rules` and the lethal bounds as `terminals` by hand (`configs/default_curriculum/rules.yaml`) | bounded variables, per-tick and per-action rule writes, and terminals. The `std/needs` template that gives the vocabulary back (q12) is *not built* |
| **Opening hours** | An `available_when` conjunct such as `time_in_window(tick, 9, 17)` | The active level's `day_length` supplies the period (q32). |

Weight and stack splitting are author policies. Before proposing a template,
check that it can express the required constraints, including what happens
when there is no room for another instance.

> **Open question for John:** is an object array a member of a group (an agent's `bag`), a group of
> its own with an owner reference, or either? VFS.md §9.2 sketched items with an `owner:
> villager_ref` and `count_over(bread, where: owner == self)` as the "has item" test. Your ruling
> names the object array as the primitive, which reads as the first form. The two differ in how
> order, capacity and the token layout work.

> **John's ruling (12 Dec 2026, CHANGES.md q11):** An object array starts as a member of a group (an agent's `bag`); an object array as its own group with an owner reference is a later template.

> **Open question for John:** are bars (needs with decay and cascades) a template over rules, or
> a primitive? They are the most-used surface in the demonstration pack, so moving them is the
> largest test of the template layer.

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q12):** Bars become a template over rules, not a primitive.

> **Open question for John:** is an affordance a primitive, or a template over a brainless group,
> custom actions and legality? Multi-tick progress (an agent committed to an affordance for
> several ticks, with refunds on interruption) is the part that looks like it needs runtime
> support.

> **John's ruling (12 Dec 2026, CHANGES.md q13):** An affordance is a template over a brainless group, custom actions and legality; multi-tick progress (commitment over several ticks, refunds on interruption) is the primitive part.

## 4. Templates (target, not built)

> **Proposal, decided (molecule ruling and q14, below):** a template is a named, versioned,
> inspectable config fragment that expands to primitives at compile time.

Properties it must have:

- **Explicit.** A pack selects a template by name and version. Nothing is applied unless named,
  so a template is never a hidden default.
- **Visible.** The compiler records the expansion in the artifact, and `inspect` shows every
  value it produced. A diagnostic in expanded content points at the pack line that selected the
  template and names the template's own line.
- **Hashed as expanded.** Identity covers the expanded values, not the template's name, so two
  packs that expand to the same world have the same world identity, and a template upgrade that
  changes a value changes identity.
- **Overridable by writing.** Overriding a field means writing it in the pack; the expansion
  records which values came from the template and which the author wrote.
- **No new semantics.** A template can only produce declarations the compiler already accepts.
  If a template needs a new capability, that capability is a primitive and goes through the
  pillars first.
- **Parameterised, not programmable.** Templates take declared parameters (a name, a capacity, a
  rate). They have no loops or conditionals of their own beyond what expansion of a list needs;
  users never write Python and template authors don't either.

> **John's ruling (12 Dec 2026, molecules):** these properties stand as the definition of a
> molecule. "No new semantics" is the ruling that a molecule is made only of atoms; "Parameterised,
> not programmable" is the ruling that users write libraries of primitives in markup, never
> Python. Molecules expand at compile time, so they cost nothing at run time; the expanded atoms
> are what the compiler lowers to tensors.

### 4.1 The standard library (target, not built)

Following the C analogy, and learning from `<String.h>`:

> **Proposal (namespace and version per template decided, q14; the deprecation path deferred by
> the no-backward-compatibility policy below; listing not decided):** templates live outside the
> compiler's core, in a library with:
>
> - a **namespace** from the first template (`std/inventory`, `std/needs`, `std/job`,
>   `std/bed`, `std/starter/small_dqn`), so names can be organised before people depend on them;
> - a **version per template** (`std/inventory@1`), separate from the compiler's version, so a
>   template can be fixed or replaced without touching the compiler;
> - a **deprecation path**: an old version keeps expanding the same way until it is removed, and
>   its removal is a loud refusal naming the replacement (in line with "no compatibility shims":
>   an old version is either supported exactly or refused);
> - **one source of truth for listing**, so the web front end and `inspect` can show what exists
>   and what each template expands to.

> **John's policy (12 Dec 2026): no backward compatibility until Hamlet is a working product
> people use.** Until then the deprecation path above is not built: a template version that
> changes simply replaces the old one, and a pack naming a removed version is refused, naming the
> replacement. Versions in names stay, so the path can be added once people depend on them.

Candidate first templates, chosen by what the reference experiments need:

| Template | Expands to | Used by |
| --- | --- | --- |
| `std/job` | an affordance (or brainless group plus action) that trades one variable for another | Schoolyard |
| `std/bed` | an affordance that restores a variable over ticks | Schoolyard |
| `std/needs` | bounded variables with per-tick decay, rule writes and an optional failure terminal | Schoolyard, the survival demonstration |
| `std/inventory` | an object array on the agent group, pick-up / use / drop actions, a capacity rule | demonstration pack's items levels |
| `std/starter/*` | brain, learner, evaluation and run values (EXPERIMENTS.md §5.3) | every experiment |

Templates are how the 20-minute target (EXPERIMENTS.md §1) is met: the Schoolyard pack's 159
lines and 200 values today (REFERENCE_EXPERIMENTS.md §1) would shrink to a few template
selections plus the values that make this experiment different.

> **Open question for John:** where does the library live: in the repo beside `configs/`, as a
> separate package, or both (a core set shipped with the compiler, others installable)?

> **John's ruling (12 Dec 2026, CHANGES.md q14):** A versioned, namespaced standard library (`std/inventory@1`) ships in the repo, and packs may define local templates, namespaced to the pack and hashed as expanded.

> **Open question for John:** can a pack define its own local templates, or only use the library?

> **John's ruling (12 Dec 2026, CHANGES.md q14):** A versioned, namespaced standard library (`std/inventory@1`) ships in the repo, and packs may define local templates, namespaced to the pack and hashed as expanded.

> **John's ruling (12 Dec 2026, molecules):** the `std/` library is Hamlet's own molecule
> library, and a pack's local templates are a user-written molecule library; both follow the
> same rules. `std/inventory` is the first molecule in this sense: the object array (an atom,
> q11) plus ownership, stacks and splits, sorting and the item commands. Under q13 an affordance
> is a molecule whose one atomic part is multi-tick progress.
>
> **Two follow-up questions for John:**
>
> 1. **[OBVIOUS] Can a molecule use another molecule?** Obvious default: yes, every molecule
>    expands in the end to atoms only, and the one it uses is pinned by version
>    (`std/needs@1`). Policy it hides: libraries come to depend on each other, so a fix to one
>    `std/` molecule reaches every library built on it, which is the `<String.h>` problem
>    again. John's "only ever made of atoms" could also be read as forbidding this.
> 2. **[OBVIOUS] Can a user's library be used outside the pack that wrote it?** q14 allows
>    pack-local templates; John's "anyone else can make their own libraries too" reads wider.
>    Obvious default: a library is its own namespace and version, imported by name, hashed as
>    expanded, the same way as `std/`. Policy it hides: Hamlet then has a library ecosystem,
>    so somebody has to decide where shared libraries live and who may publish one.

> **John's ruling (12 Dec 2026, CHANGES.md q60):** A molecule may use another molecule, pinned by version; everything expands in the end to atoms only.

> **John's ruling (12 Dec 2026, CHANGES.md q61):** A user's molecule library may be used outside the pack that wrote it, as its own namespace and version, imported by name and hashed as expanded, like `std/`. Where shared libraries live is left for later.

## 5. What this means for the pillars

| Pillar | Consequence |
| --- | --- |
| VFS | object and object array become first-class state; reductions run over them (VFS.md §9-10) |
| UAC | inventory, needs and opening hours move toward templates; UAC keeps only primitives (UAC.md §6-7). *Landed since (#121):* needs and opening hours have left core and are written by hand as rules, terminals and `available_when`; their templates are not built |
| Compiler | a template expansion stage before parsing families, with source maps that survive expansion (COMPILER.md §12) |
| BAC | starters are templates for brain and learner; the brain pipeline's action filters (BAC.md §3) are primitives |
| Strata | unchanged: space is already a small set of primitives |

## 6. Open questions for John (collected)

1. **Decided 12 Dec 2026 (John accepted the lean): the primitive test stands: a primitive needs its own compiler semantics and cannot be expressed by composing others.** (CHANGES.md q10) Was: Is the primitive test in §2 the right one?
2. **Decided 12 Dec 2026 (John accepted the lean): an object array starts as a member of a group (an agent's `bag`); an object array as its own group with an owner reference is a later template.** (CHANGES.md q11) Was: Object array: a member of a group, its own group with an owner, or either?
3. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): bars become a template over rules, not a primitive.** (CHANGES.md q12) Was: Bars: template over rules, or primitive?
4. **Decided 12 Dec 2026 (John accepted the lean): an affordance is a template over a brainless group, custom actions and legality; multi-tick progress (commitment over several ticks, refunds on interruption) is the primitive part.** (CHANGES.md q13) Was: Affordance: primitive, or template with multi-tick progress as the primitive part?
5. **Decided 12 Dec 2026 (John accepted the lean): a versioned, namespaced standard library (`std/inventory@1`) ships in the repo, and packs may define local templates, namespaced to the pack and hashed as expanded.** (CHANGES.md q14) Was: Where does the template library live?
6. **Decided 12 Dec 2026 (John accepted the lean): a versioned, namespaced standard library (`std/inventory@1`) ships in the repo, and packs may define local templates, namespaced to the pack and hashed as expanded.** (CHANGES.md q14) Was: Can a pack define local templates?
