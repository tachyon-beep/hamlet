"""An author meets one refusal per mistake in a stack of layers, at the line that has to change."""

import shutil

import pytest

from townlet.universe.authoring import compile_result

LEVEL = "L0_test"
SETTINGS = ["activation: relu", "dropout: 0.0", "layer_norm: false"]
UNUSED = "Extra inputs are not permitted. Remove {0}. No layer would use it, because hidden is []"
STACKS = pytest.mark.parametrize("slot,kind", [("encoder", "flat_mlp"), ("head", "q")])


def _pack(root, **stacks):
    """Write each named stack as block YAML, one field per line."""
    pack = shutil.copytree("configs/test/model_config", root, ignore=shutil.ignore_patterns(".compiled"))
    declared = {"encoder": ["type: flat_mlp", "hidden: [8]", *SETTINGS], "head": ["type: q", "hidden: []"], **stacks}
    lines = ["brain:", "  reward: reward", "  description: Layer settings", "  memory: {type: none}"]
    for slot, fields in declared.items():
        lines += [f"  {slot}:", *(f"    {field}" for field in fields)]
    (pack / "brain.yaml").write_text("\n".join(lines) + "\n")
    return pack, lines


@STACKS
@pytest.mark.parametrize(
    "fields,refused",
    [
        (["hidden: []", "dropout: 0.1"], [("dropout: 0.1", "dropout", UNUSED)]),
        (["hidden: []", *SETTINGS], [(line, line.split(":")[0], UNUSED) for line in SETTINGS]),
        (["hidden: [64]", *SETTINGS[1:]], [(None, "activation", "Field required")]),
        (["hidden: [64]"], [(None, line.split(":")[0], "Field required") for line in SETTINGS]),
        ([], [(None, "hidden", "Field required")]),
        (SETTINGS, [(None, "hidden", "Field required")]),
        (["hidden: 64"], [("hidden: 64", "hidden", "Input should be a valid list")]),
        (["hidden: []", "width: 8"], [("width: 8", "width", "Extra inputs are not permitted")]),
        (["hidden: [64]", *SETTINGS, "width: 8"], [("width: 8", "width", "Extra inputs are not permitted")]),
    ],
    ids=["one-unused", "all-unused", "one-missing", "all-missing", "bare", "no-hidden", "wrong-type", "unknown", "unknown-with-layers"],
)
def test_each_mistake_is_refused_once_at_its_own_line(tmp_path, slot, kind, fields, refused):
    pack, lines = _pack(tmp_path / "pack", **{slot: [f"type: {kind}", *fields]})
    start = lines.index(f"  {slot}:")
    expected = set()
    for written, field, message in refused:
        # A missing field is reported at the stack that needs it.
        line = start + 1 if written is None else lines.index(f"    {written}", start) + 1
        text = f"Invalid brain declaration ({slot}.{field}): {message.format(field)}"
        expected.add((f"{pack}/brain.yaml:{line}", f"brain:{slot}.{field}", text))
    result = compile_result(pack, cache="off")
    assert result.universe is None
    assert len(result.diagnostics) == len(expected)
    assert {(issue.location, issue.field_path, issue.message) for issue in result.diagnostics} == expected


def test_one_network_without_hidden_layers_has_one_identity(tmp_path):
    block, _ = _pack(tmp_path / "block", encoder=["type: flat_mlp", "hidden: []"])
    flow = shutil.copytree(block, tmp_path / "flow")
    (flow / "brain.yaml").write_text(
        "brain: {head: {hidden: [], type: q}, memory: {type: none}, reward: reward,\n"
        "  encoder: {hidden: [], type: flat_mlp}, description: The same network}\n"
    )
    first, second = (compile_result(pack, cache="off").universe.get_level(LEVEL) for pack in (block, flow))
    assert first.brain_hash == second.brain_hash
