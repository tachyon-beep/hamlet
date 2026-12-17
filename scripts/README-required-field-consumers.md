# Required-field consumer report (prototype)

The [no-defaults lint](README-no-defaults-lint.md) checks that a setting is not
omitted. It cannot tell whether a required field is used. This report lists each
required field of one declaration family and says how it is consumed. It is the
prototype asked for in [issue #159](https://github.com/tachyon-beep/hamlet/issues/159).

It is a report and not a gate. No CI job runs it, and it exits 0 whenever the
analysis completes. The recorded result for the `rules` family, with each finding
checked by hand, is in
[docs/experiments/required-field-consumers-159.md](../docs/experiments/required-field-consumers-159.md).

## Run it

From the repository root. Both commands run on the CPU.

```bash
uv run python scripts/required_field_consumers.py --family rules --format text --sites 4
```

`--sites` limits the evidence listed for a behavioural field. A field that is not
behavioural always lists every site, because that is what a reader has to check.
`--format json` writes every site of every field.

The companion script runs a real pack and compares the reads that execute with the
reads the report found in source. It takes about 20 seconds.

```bash
uv run python scripts/required_field_consumers_runtime.py --family rules \
    --pack configs/simple --level L0_simple --steps 60 \
    --product CompiledVTCTransitionRule --product VTCTransitionRuleProgram --product VTCWriteRefusal
```

## The three classes

| Class | Meaning |
|-------|---------|
| behavioural | Some read reaches a branch test, a sort key, or a call outside `src/townlet`. |
| identity/metadata only | Every read ends in a raised or asserted message, a log call, or a declared sink. |
| none | No read reaches any of those. |

A call outside the scan root (`torch`, the standard library) is assumed to compute.
The report says so in the basis column when that assumption is the only evidence.
A field read only by its own class's validators is behavioural with the basis
`declaration validators only`: it can refuse a pack but nothing executes it.

## Method

The report is static. It parses `src/townlet` and imports nothing from it. It
combines source analysis with a small declared registry.

1. **Required fields.** A class-body annotation with no value, with `...`, or with a
   `Field(...)` call that supplies no default. A test checks the result for the
   `rules` classes against Pydantic's own `model_fields`.
2. **Types.** Each local name gets a class from parameter and variable annotations,
   constructors, `model_validate`, annotated returns, class field annotations,
   `except` clauses and loops over typed sequences. `x.field` is a read of
   `Class.field` only when `x` has a class. A read on a receiver with no class
   is listed in the "untyped same-name reads" column and never counted.
3. **Values.** A read value is followed through local names, containers, call
   arguments into the callee's parameters, and returns back to the caller. A tuple
   return keeps one value per position.
4. **Indirect reads.** A value passed to a class constructor, or assigned to an
   attribute, continues at every typed read of that field. A field copied into a
   compiled record under another name is followed this way, through any number of
   records. The report names the records in "Copied into".
5. **Text.** A value formatted into a string becomes text. Text counts as metadata
   when it is raised, asserted or logged. A test for `None` on text is ignored,
   because whether a message exists says nothing about what was formatted into it.
   Text that is compared, hashed or passed outside the scan root still counts as
   behaviour.
6. **Containers.** A field that holds other declarations of the family, such as
   `rules` or `writes`, takes the strongest class among their fields.
7. **Registry.** The family entry in `FAMILIES` declares what the tracer cannot
   derive. For `rules` that is three hash functions in `townlet/identity.py` that
   read values by reflection, the compiler's diagnostic record
   `CompilationMessage`, and the two descriptors that expose a family on the
   parsed pack. A registry entry can only declare a metadata kind.

The analysis is flow-insensitive within a function and context-insensitive across
calls. It runs every function to a fixed point of the return summaries. On this
repository that takes 10 rounds and 10 to 15 seconds.

## What it cannot see

Each item below was found on this codebase.

- **Receivers with no class.** Unannotated parameters, values pulled from an
  untyped dict, and descriptors with a generic `__get__`. Without the two
  registered descriptors the report misses the reads of four fields at
  `universe/validation/static_access.py:269-271`. The companion script measured
  this: 93 of 109 executed read sites resolved without them, 97 with them.
- **Reflection.** `getattr`, `dataclasses.fields`, `model_dump`. The identity hash
  reads every product field at `identity.py:113`. Those are the remaining 12
  unresolved sites, and the registry covers them. `encode_declarations` calls
  `model_dump` on a generic value at `universe/families.py:689`. The report does
  not see it.
- **Access by string key.** Fragment merging reads `version` from the raw mapping
  through `Catalog(..., frozenset({"version"}), ...)`. The report counts string
  constants equal to a field name in the "string mentions" column and cannot
  tell which matter.
- **Hashes of text.** `DeclarationStore.config_hash` hashes the pack's YAML text,
  so every authored value moves it.
- **Schema constraints.** `min_length`, `Literal[...]` and other Pydantic checks
  run inside Pydantic.
- **Readers outside the scan root.** `scripts/`, `tests/` and `frontend/`.
- **Implicit flow.** A branch on one value that decides whether another is used.

The companion script has its own limit. It patches `__getattribute__`, so it
sees Python attribute reads and not Pydantic's own serialization or validation.
It covers one pack and one level.

## Where it is wrong, and in which direction

A *finding* is a field reported as not behavioural.

**A false finding** reports a behavioural field as metadata or unused. Every blind
spot above produces one when the unseen read is the field's only behavioural
consumer. A registry entry that declares too much also produces one: a hash
declared as an identity sink hides any use of the digest as a seed or a key. For
`rules` no false finding was found by hand.

**A missed finding** reports a metadata field as behavioural. This is the common
error here, for four reasons.

- One label stands for a field on every instance, and one summary stands for a
  function at every call. A value stored in a shared record is merged with
  everything else stored there. Nine of the thirteen behavioural fields list
  2,559 to 2,565 branch sites. They do not have that many consumers. They
  reach the expression engine or a shared record and the count stops meaning
  anything.
- A call outside the scan root is assumed to compute.
- A validator counts as behaviour.
- Diagnostics inspect their own text. A `CompilationError` removes duplicate
  hints and tests whether it has any.

The one field that matters in the recorded result shows how thin the margin is.
While the tracer was being built, `telemetry_label` was reported as behavioural
with 4,810 branch sites, then as metadata for the wrong reason, then as
behavioural three more times. Each change came from one precision rule or one
registry entry: per-position tuple returns, built-in exception constructors, an
exception's `super().__init__`, and `CompilationMessage`. Each was checked
against the source. The fixtures have a test for each, and the test fails when
the rule is removed.

## What a gate would need

1. **A decision on validators.** Whether a field that is only validated, or only
   hashed, is acceptable.
2. **No open items.** Every untyped same-name read, whole-object hand-off and
   string mention would have to be resolved or waived by name. For `rules` that is
   68 untyped reads and 111 string mentions across the fifteen fields, most of
   them on common names such as `id`, `version`, `clamp` and `condition`. Only the
   ones for `version` and `telemetry_label` were checked by hand.
3. **A reviewed registry per family.** Each entry is a human claim. The prototype
   has entries for `rules` only.
4. **A waiver list with reasons**, as the no-defaults lint has, for fields that are
   deliberately diagnostic.
5. **Stability.** A refactor that moves a read behind an untyped helper turns a
   used field into a finding. A gate would fail for reasons that have nothing to
   do with the declaration.
6. **More than one family.** Only `rules` has been run and checked.

## Source report or compiler check

A compiler check is the better final form. This is an inference from the work
above. It agrees with the decision already recorded for the no-defaults rule in
[COMPILER.md §11](../docs/architecture/COMPILER.md#111-how-no-hidden-defaults-is-enforced-today).

The source report has to recover three things the compiler already holds: which
class each value has, which declaration field fills which product field, and
which functions hash or publish a value. It recovers them by inference and by a
hand-kept registry, and the result for a real field depended on single rules.
It also errs silently in the direction that hides findings.

The compiler lowers each family in one place and already marks fields that stay
out of the hash with `identity: False`. A check there could state each field's
role beside the field (behaviour, identity, diagnostic) and refuse a family
whose lowering leaves a required field with no stated role. That is exact, it
cannot be broken by an unrelated refactor, and the role is reviewed where the
field is declared. It does not prove the stated role is true, so it needs the
kind of audit this report gives.

The source report is still useful once per family as that audit. It found both
non-behavioural fields in `rules` and gave the sites to check.

## Related

- [No-defaults lint](README-no-defaults-lint.md)
- [Compiler checks](../docs/architecture/COMPILER.md#111-how-no-hidden-defaults-is-enforced-today)
