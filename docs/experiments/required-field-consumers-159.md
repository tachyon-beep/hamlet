# Required fields with no behavioural consumer: the `rules` family

This is the prototype report for [issue #159](https://github.com/tachyon-beep/hamlet/issues/159).
It asks, for each required field of the `rules` declaration, whether any execution
path uses it.

Two of the fifteen required fields have no behavioural consumer.
`telemetry_label` on a rule write reaches only the text of errors and assertions.
`version` on the declaration reaches only the identity hash and the fragment
merge. The other thirteen change what the simulation does. Both findings held up
when checked by hand. Nothing was removed or changed: whether either field should
stay required is an owner decision, and removing one would move the schema.

The report is a prototype and is not a gate. All runs are CPU-only.

## How to read this

Each claim is marked **measured** (a number from a run of the committed scripts),
**read** (taken from the source by hand) or **inferred** (an interpretation).
The method, its limits and the commands are in
[`scripts/README-required-field-consumers.md`](../../scripts/README-required-field-consumers.md).
The recorded outputs are
[`required-field-consumers-159-rules.txt`](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/docs/experiments/required-field-consumers-159-rules.txt) and
[`required-field-consumers-159-runtime.txt`](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/docs/experiments/required-field-consumers-159-runtime.txt).
They were produced at commit `ba982172`. File and line references are to that commit
and are relative to `src/townlet`.

## Why this family

**Read.** The issue cites `rules` as its example. The family is small: three classes
and fifteen required fields, none with a default. It is lowered in one function
(`lower_vtc_transition_rules`, `vfs/vtc.py:1963`) into one compiled record
(`CompiledVTCTransitionRule`). `id` becomes `rule_id` there, and `variable_id`,
`phase`, `priority` and `condition` are resolved or combined before they are
stored. Its identity is taken on the compiled program and not on the declaration
(`universe/families.py:283`), so a field can be authored, required and still
outside the hash. That makes it a fair test of indirect reads.

## Result

**Measured**, from the recorded output.

| Class | Field | Class of consumption | Basis | Reaches the hash |
|---|---|---|---|---|
| `RulesConfig` | `version` | identity/metadata only | identity | yes |
| `RulesConfig` | `rules` | behavioural | branch test or sort key | yes |
| `TransitionRuleConfig` | `id` | behavioural | branch test or sort key | yes |
| `TransitionRuleConfig` | `phase` | behavioural | branch test or sort key | yes |
| `TransitionRuleConfig` | `condition` | behavioural | branch test or sort key | yes |
| `TransitionRuleConfig` | `writes` | behavioural | branch test or sort key | yes |
| `TransitionRuleConfig` | `priority` | behavioural | branch test or sort key | yes |
| `TransitionRuleWriteConfig` | `variable_id` | behavioural | branch test or sort key | yes |
| `TransitionRuleWriteConfig` | `expression` | behavioural | branch test or sort key | yes |
| `TransitionRuleWriteConfig` | `composition` | behavioural | branch test or sort key | yes |
| `TransitionRuleWriteConfig` | `condition` | behavioural | branch test or sort key | yes |
| `TransitionRuleWriteConfig` | `clamp` | behavioural | branch test or sort key | yes |
| `TransitionRuleWriteConfig` | `phase` | behavioural | branch test or sort key | yes |
| `TransitionRuleWriteConfig` | `priority` | behavioural | branch test or sort key | yes |
| `TransitionRuleWriteConfig` | `telemetry_label` | identity/metadata only | message | no |

No field is in the class `none`. The analysis reached its fixed point in 10 rounds
over 235 files.

**Read.** The thirteen behavioural rows were not checked site by site. For each, the
first sites the report lists are real: `phase` and `priority` order the compiled
program (`vfs/vtc.py:2177`), `id` keys the random draws of a rule
(`vfs/vtc.py:1775`), and `clamp`, `composition`, `expression` and both conditions
are read by `VTCTransitionRuleProgram` when it runs. The site counts for nine of
them (2,559 to 2,565 branch sites) are not credible as counts. The README explains
why.

## Finding 1: `telemetry_label` on a rule write

`config/rules_config.py:96`. Required, nullable, marked `identity: False`.

**Measured.** The report lists six sites, all of kind `message`, reached through two
records:

- `CompiledVTCTransitionRule.telemetry_label`, read at `vfs/vtc.py:1739` and `1942`
  (assertion messages), `1915` (a raised `ValueError`) and through
  `to_storage_dtype` at `vfs/storage_dtype.py:84` (a raised `ValueError`).
- `VTCWriteRefusal.message`, read at `vfs/vtc.py:844` (the text of
  `VTCWriteRefusalError`) and `universe/compiler.py:571` (a `CompilationMessage`).

**Read.** Checked by hand:

- The declaration field is read at one place, `vfs/vtc.py:2005`, which derives
  `label`. `label` goes to the compiled record (`2162`) and into `prefix` (`2006`).
- `prefix` is used in four refusal messages in that function and passed to eight
  helpers. In the function and in all eight helpers, every use of `prefix` is
  inside an f-string that becomes refusal text. This was checked with a small AST
  script that is not committed.
- `VTCWriteRefusal.message` has two readers in `src/townlet`, the two the report
  lists.
- `CompiledVTCTransitionRule.telemetry_label` has the four readers the report
  lists. The other reads of an attribute called `telemetry_label` in `vfs/vtc.py`
  and `vfs/transition_schedule.py` are on action writes and bounds clamps, which
  are other classes.
- Under `src/townlet` the name appears only in `config/actions_config.py`,
  `config/rules_config.py`, `vfs/schema.py`, `vfs/vtc.py` and
  `vfs/transition_schedule.py`. Nothing in telemetry, recording, the demo server or
  the frontend reads it.

**Measured.** The companion run executed one read of the declaration field and one
of the product field. The identity hash read twelve product fields by reflection at
`identity.py:113` and `telemetry_label` was not among them.

**Read.** Three consumers the report cannot see:

- `DeclarationStore.config_hash` (`universe/declarations.py:184`) hashes the pack's
  YAML text, so an authored label changes `config_hash`.
- `encode_declarations` (`universe/families.py:689`) writes the declaration into
  the compiled cache with `model_dump`.
- Pydantic enforces `min_length=1`.

None of them changes a run.

**Measured.** The 69 `rules.yaml` files under `configs/` hold 554 rule writes, and
the one other file that declares rules (`configs/reference/workshop/mechanics.yaml`)
holds 2. All 556 write `telemetry_label: null`
(`grep -rhoE "telemetry_label: *[^,}]*" configs --include=rules.yaml | sort | uniq -c`,
and the same for `mechanics.yaml`). The other 18 authored labels under `configs/`
are on action writes.

**Inferred.** The class is right. The field names a write in error text and has no
other effect. Despite its name it never reaches telemetry.
[The schema page](../config-schemas/rules.md) already calls it "a nonempty name
for diagnostics".

## Finding 2: `version` on the declaration

`config/rules_config.py:152`. Required, `Literal["1.0"]`.

**Measured.** The report lists one site: `universe/families.py:286`, where
`_resolved_rule_identity` hashes `(value.version, ctx.rule_program)`.

**Read.** Checked by hand:

- `grep -rn "\.version\b" src/townlet` finds no other read of a `RulesConfig`. Its
  other hits are `sys.version`, the experiment declaration's `version` and the
  variable registry's change counter. The two untyped same-name reads the report
  counts are the two `sys.version` reads (`universe/compiler.py:742`,
  `universe/compilers/metadata.py:65`).
- The family's `Catalog` names `version` as a header
  (`universe/families.py:516`). Fragment merging accepts a repeated header only
  when the fragments agree (`universe/declarations.py:432`). That is a read by
  string key on the raw mapping, before validation. The report cannot see it. It
  is one of the 32 string mentions in the table. Five of the 32 are catalog
  headers in `universe/families.py`. The other 27 are in files that hold
  checkpoint, recording, curriculum and exploration state. Those were checked by
  file and not line by line.
- The annotation admits one value, so the field cannot vary between two valid
  packs. Its contribution to the hash is a constant.
- `config_hash` and the compiled cache hold it, as for any authored value.

**Measured.** All 69 `rules.yaml` files write `version: "1.0"`, as the type requires.

**Inferred.** The class is right for execution: nothing branches on the value. It is
incomplete as a description, because the merge header is a second consumer the
report missed. That consumer is structural and does not change a run either.

## Checking the tracer

### Reads that executed

**Measured.** The companion script compiled `configs/simple`, stepped `L0_simple`
for 60 steps and recorded every read of the three declaration classes,
`CompiledVTCTransitionRule`, `VTCTransitionRuleProgram` and `VTCWriteRefusal`.

| | Executed read sites | Resolved by the tracer | Not resolved |
|---|---|---|---|
| With the registered descriptors | 109 | 97 | 12 |
| With `_TOWNLET_ACCESSORS` emptied | 109 | 93 | 16 |

The twelve are all at `identity.py:113`, the reflection inside the hash, which the
registry declares as a sink. The four extra are at
`universe/validation/static_access.py:269-271`, where `level.rules` comes from a
descriptor. The second row is not in the recorded file. Reproduce it by setting
`_TOWNLET_ACCESSORS` to an empty mapping. The class of every field stayed the same
in that run because the four fields have other consumers.

**Inferred.** This is the mechanism for a false finding. Had one of those lines been
a field's only behavioural read, the report would have called the field unused.
The run covers one pack and no refusal path, so `VTCWriteRefusal` was never read.

### Fixtures

**Measured.** The toy family in `tests/test_townlet/fixtures/required_field_consumers`
has one field per case: used directly, used through a compiled record (as a branch
and as a sort key), unused, copied into a record nothing reads, formatted into a
refusal only, logged through a compiled record, hashed only, stored in a declared
diagnostic record, read only behind a registered descriptor, validated only, and a
container of declarations. Each weakening below was applied to the script alone and
made at least one test fail.

| Weakening | Tests that failed |
|---|---|
| A branch test is not behaviour | 5 |
| Constructor arguments are not followed into the record | 5 |
| Reads are matched by attribute name | 2 |
| A copy into a record counts as a use | 5 |
| A tuple return is one value | 2 |
| A `None` test reads the text inside a message | 2 |
| A raised message is behaviour | 4 |
| A logged value is behaviour | 1 |
| Declared sinks are ignored | 2 |
| Validator-only evidence is not distinguished | 1 |
| A container is classified by its own uses alone | 1 |
| `Field(default=...)` counts as required | 3 |
| Formatted text is not distinguished from the value | 2 |
| An exception's `super().__init__(text)` is an unseen call | 2 |
| Constructing a built-in exception is an unseen call | 1 |
| A sort key is not behaviour | 1 |
| A sort-key lambda's parameter has no class | 1 |
| A field read carries its receiver's labels | 2 |
| Registered descriptors are ignored | 1 |

No test asserts how a real `rules` field is consumed. The two tests that run on the
real tree check that the report covers exactly the fields Pydantic requires and
that the analysis converges.

## Decisions for the owner

1. **`telemetry_label` on rule writes.** Every rule write must spell
   `telemetry_label`, and all 556 under `configs/` spell it `null`, for a value
   that only names the write in error text.
   Keeping it required, giving it a derived value always, or removing it are all
   open. Removing it changes the declaration schema, every `rules.yaml` and the
   migration tool. It would move `config_hash`. It would not move the rules
   identity, because the field is outside it.
2. **`version` on `rules`.** A required field with one legal value, inside the
   identity. Removing it moves the rules hash. The same header exists on four
   other catalog families (`universe/families.py:471-507`), which this report did
   not analyse.
3. **The name.** `telemetry_label` has no telemetry consumer.
4. **Action writes.** `WriteSpec.telemetry_label` (`vfs/schema.py:446`) is required
   and not nullable on action writes. It belongs to another family and was not
   analysed. Some of its readers format it into a `site=` string, and what reads
   that string was not traced.

**For 0.2.1, accepted by the owner on 17 December 2026.** Neither field changes in this
release.
Declaration schema 4.0.0 is frozen, and removing or renaming a field moves it. This
is a deferral and not a finding that the fields are wanted: a required field with no
behavioural consumer is what the compiler check planned under A48 is meant to
refuse. Items 1 to 4 go to that work.

## Not done

- Only `rules` was analysed.
- The thirteen behavioural rows were spot-checked and not verified site by site.
- No CUDA run. Nothing here needs one.
