# Taking a trained model out of Hamlet: the contract and what a guide needs

A studio prototypes a decision in Hamlet and
continues training in its own game. The [decisions](DECISIONS.md#later-amendments)
and [handoff decision](../design/execution-and-training.md#hand-the-model-to-a-developer)
require a trainable model, a documented interface and a guide.

## Scope

The developer owns the game plugin. Hamlet supplies enough information
to form the inputs, interpret the choices and **update the inherited
parameters from new game experience**. Running inference alone cannot
establish that outcome. Recreating the entire Hamlet training run inside
the game is a separate, unresolved question.

Q36 requires export to reuse [policy-transfer checks](BAC.md#210-transfer).
The game needs a checkable description of its side of the interface.
It need not load Hamlet YAML. The [first supported profile](#which-combinations-can-travel)
is agreed. The packaging and guide remain design work.

### One export, three uses

[One package](DECISIONS.md#sharing-a-run-or-a-brain) holds the weights in a
format that cannot carry code, the config, and a description of what the brain
reads and can do.

| Use | What happens | What Hamlet promises |
| --- | --- | --- |
| Play it | The brain acts and does not learn | It plays as exported |
| Train it further in Hamlet | A new run starts from its weights | The new run follows its own contract. Nothing about what it learns |
| Train it further in another game | The developer's plugin updates the weights | The package describes the interface. The rest belongs to the plugin |

Identical results are promised only on the same [execution
profile](RUNTIME.md#81-what-is-promised). A brain that plays or trains
elsewhere carries no such promise.

Weights alone do not continue the old run. They leave out the replay buffer, the
optimiser's state, how far exploration had wound down and the random state.
Inside Hamlet, [transfer](BAC.md#210-transfer) already starts a run from existing
weights. It accepts only `token_set` brains and reads the original run's files,
not a package.

## Status

| Operation | Current boundary |
| --- | --- |
| Resume training in Hamlet | [Checkpoint admission](RUNTIME.md#84-restore-and-its-refusals) verifies the run, effective level, learner, replay and accepted boundary. |
| Evaluate or serve a checkpoint | [Evaluation](../config-schemas/evaluation.md) and [live projection](VISUALISATION.md) run a policy under a verified interface. |
| Transfer parameters inside Hamlet | [Trainable transfer](BAC.md#210-transfer) copies compatible parameters from a verified token-set donor, reports changes and leaves the donor intact. The runner starts a new run. The population operation also supports a settled recipient. |
| Continue training in another engine | [Later design](../roadmap.md). The portable package and guide remain to build. |

Hamlet [reads a checkpoint as data](../../SECURITY.md#trust-boundaries)
in each of these operations. A checkpoint is still no format for
sharing. It holds the whole run, and its digest does not show who made
it.

A model trained on a small prototype may learn useful features. How much
survives a change in fidelity, population or timing is an empirical
question. The contract tells the developer which meanings changed and
what can be reused.

A [standalone experiment](../design/compiler.md#what-the-recipient-gets)
would let another installation run the published Hamlet experiment.
That requires its own compatibility checks. A [local cache hit](../design/compiler.md#what-can-be-reused)
establishes neither portability nor compatibility with the game.

### Which combinations can travel?

| Observation, decision and learner | Training in Hamlet today | Policy transfer in Hamlet today | External training |
| --- | --- | --- | --- |
| Positional `flat_mlp`, finite menu, DQN | Supported with the selected layout | Refused | Path undecided |
| `token_set`, finite menu, DQN | Supported | Subject to the checks below | Agreed first for a stateless model with a Q head and one-step DQN |
| Authored image input or direct continuous output | Later design | Unavailable | Needs its own model and learner contract |

**[Approved first handoff](DECISIONS.md#later-product-scope).**
Use a stateless token-set encoder, a Q head, a finite action menu and
one-step vanilla DQN. Demonstrate a real update to inherited parameters
from new play. Both current Hamlet encoders also support dueling heads
and LSTM memory. Those options, flat inputs and direct controls need
separate export coverage.

The profile fixes the supported model and update method. Authors define
experiment behaviour in VFS, including observation calculations,
legality, reward delivery and stopping conditions. Carry the effective
rules, inputs, units and sampling times into the handoff. A developer
must be able to identify the corresponding game-side readings and check
the results. A changed VFS rule needs no scenario-specific Hamlet code.

## The contract an outside game must meet

Describe the inputs and controls the selected brain actually uses.
Today Hamlet uses token observations and a finite action menu. The
[wider design](#authored-sensors-and-direct-controls) also covers
sensor images and direct control. All forms share the requirements for
timing, permissions, compatibility and continued training.

**Token observations.** Read the selected level's
[TokenSpec](../../src/townlet/universe/dto/token_spec.py). Record token
types, capacities, row order, presence, feature meanings, units,
normalisation, visibility and permissions. A missing entity clears its
presence and payload while preserving its slot. Distinguish the compact
`row_layout()` and `total_dims` from the fixed rows described by
`fixed_row_layout()` and `fixed_total_dims`. A weights file alone omits
[static network inputs](../../src/townlet/agent/token_input.py) rebuilt
from the compiled specification.

- Preserve spatial rank, padding, axis order, scales and relative offsets.
  Spatial payloads widen beyond the base width. Read the actual schema
  and layout hashes for the named level. A single historical schema
  prefix cannot identify every supported level.
- Preserve [item and member joins](../config-schemas/brain.md#item-join).
  An item's `item_slot` and its member's `owner_slot` link state to that
  item. The item row's own `owner_slot` and applicability flag describe
  a separate holder relation. Effect subject disclosure has independent
  permissions. Changing capacity can change normalised coordinates.
- Provide the selector catalogue, learned identity keys, traits, binding
  warnings and `item_join` setting. A flat network expands compact item
  selectors into presence-masked one-hot inputs. A set encoder uses the
  selector to find identities and traits. Wider populations can change
  pooling behaviour even when every parameter fits.

**Menu actions.** Use the level's ordered [action metadata](../config-schemas/enabled_actions.md),
including disabled IDs. Preserve movement meanings, custom conditions,
object selectors, requested programs and action timing. The entry mask
reflects the enabled set and current legality. For example, an interaction
can be reachable and available yet fail every `requires` check at
resolution. Preserve the proposal where available, the executed choice,
its outcome and the successor mask separately. A game cannot safely
map two actions by position alone. A future brain with filters also
needs its vetoes, defaults and arbitration rules. For a constrained
objective preserve the [permitted successor set](DECISIONS.md#evaluation-and-participant-decisions)
used in learning. An unrestricted estimate requires its own explicit
objective.

**Time and memory.** Specify when an observation is sampled, when an
action takes effect, how many simulation ticks it occupies and when
its consequences become visible. Document the current helper period
when an input depends on `day_length` or `time_in_window`. In the
[target design](DECISIONS.md#clocks-and-dates), authors compose
time of day and dates with VFS primitives. Preserve those calculations,
their exposure and cadence independently of the learner's update clock.
The current LSTM carries state through one episode and resets at its
start. [Persistent memory](BAC.md#acting-memory-and-training-history)
will also require ownership, reassignment, masking and reset rules for
each copy. A new game session cannot assume access to training memories.

**Learning.** Explain the original reward binding, delivery and target
transform, discount, stopping and bootstrapping rules, replay inputs
and training objectives. For example, a true terminal suppresses
continuation while a time limit keeps the recorded successor. An
external learner needs the information required by its own update.
Identify which components can train, what starts fresh and what was
inherited. Authorisation to use a model alone grants no access to
private examples or privileged training inputs.

**Compatibility.** Reuse the [verified transfer plan](../config-schemas/brain.md#read-the-plan-before-installation).
Check the schema, effective brain, action meanings and reward assumptions.
Show before and after values for changed scales, bindings, rights, timing,
memory and learning settings. Even a permitted scale change can alter a
decision. A partial policy transfer still checks every head. Starting
a new brain with a reused component and a different reward is a
[separate future operation](BAC.md#component-reuse-and-update-permissions).
Flat models require their precise positional layout and currently cannot
use policy transfer. Their export path remains undecided.

For each supported profile, identify differences that permit reuse
with a notice, those that exclude a component and those that prevent
installation. A changed reward cannot silently pass the current policy
check. Report any unsupported or unverifiable mapping before copying
parameters. Numerical tolerances and packaging details for the first
profile remain to be specified.

### Authored sensors and direct controls

**Target.** Carry the selected level’s effective constants and VFS
transformations through the handoff. Identify each input’s source,
permitted recipient and sampling instant. Record when a control
captures a value and when it reads current state. A change in meaning
can invalidate the interface even if every tensor keeps its shape.

| Interface | What the game must reproduce for the selected model |
| --- | --- |
| [Authored sensor](VISUALISATION.md#5-space-synthetic-inputs-and-sensors) | Attachment and pose, frame of reference, range, visibility, sampling phase, delay, filtering, masks and absence. Distinguish authorised structured readings from image inputs. For images include projection, resolution, channels, scene appearance and preprocessing. Spectator overlays and camera movements supply no policy inputs. |
| [Direct control](../design/space.md#how-hard-to-push) | Output shape, axes, units, ranges, direction, intensity, duration and any declared mapping to discrete steps. Keep the proposed control, the permitted request and the motion Strata resolved distinct, including interruption and rejection. Preserve the evidence the learner needs for each. |

For example, a worker requests a three-tick burst. The request fixes
the intensity at departure. A VFS rule reads health on each tick to
compute speed. If health falls on tick two, the game must use the new
health while retaining the original request. A rule that captures
health at departure defines a different experiment.

Refuse an incompatible handoff and identify the mismatched input or
output. A menu-only interface cannot round a vector to the nearest
button without an authored mapping. A spectator image cannot replace
a missing sensor frame. The studio owns the plugin implementing the
game side of this contract.

## What the guide would need (target, not built)

The guide must follow the first profile from a named publication to
one verified update in the game. The sequence below is illustrative.

1. **Identify the source.** Select the experiment, level, brain and
   publication. Package trainable parameters, construction details,
   versioned interface data and identity checks. Generate or check the
   interface against compiled declarations to prevent drift.
2. **Map a decision.** Supply permitted examples of inputs, memory,
   masks and outputs, including absence, a refused choice and a reset
   where applicable. Compare identities and masks exactly. Declare
   absolute and relative tolerances for numerical outputs on the named
   devices and precision. Check the selected action separately, including
   ties. For a continuous request, follow its effect over time.
3. **Review changes.** Show compatible, excluded and newly initialised
   parameters before installation. Demonstrate a changed input scale and
   a refused action mismatch. Record any deliberate differences between
   the miniature and game.
4. **Train in the game.** Obtain new game experience, verify the target
   and trace a nonzero update from that experience to an inherited parameter.
   Verify that the original publication remains unchanged. Report this
   separately from a claim that the policy performs well in the game.

For example, give the first profile's DQN a delivered reward of 1,
no reward transform, a discount of 0.5 and successor scores of 4 and
9. Only the first action is legal. A time cap retains the successor
and gives a target of `1 + 0.5 × 4 = 3`. A true terminal gives 1.
A parameter can move even when the plugin uses the wrong target.

## Related

- [Reward delivery](../config-schemas/drive.md) and [learner transforms](../config-schemas/learner.md#reward-transforms)
- [Action resolution](UAC.md) and [space and movement](STRATA.md)
- [Policy-transfer requirements](../../openspec/specs/policy-transfer/spec.md)
