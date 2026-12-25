"""Migrate brain declarations by wrapper without reformatting the pack."""

import pytest
import yaml

from scripts.migration_0_2_1.q_head import migrate
from scripts.migration_0_2_1.yaml_edit import insert_fields
from townlet.universe.declarations import DeclarationLoader


@pytest.mark.parametrize(
    "head", ["\n    *key : q\n    hidden: [8]", " &head\n    ? type\n    : q\n    hidden: [8]", " {*key : q, hidden: [8]}"]
)
def test_first_entry_uses_the_key_location_in_this_mapping(tmp_path, head):
    path = tmp_path / "brain.yml"
    encoder = "brain:\n  encoder:\n    &key type: flat_mlp\n    activation: elu\n"
    source = encoder + "  head:" + head + "\n"
    path.write_text(source)
    migrate(tmp_path)
    result = path.read_text()
    assert result.startswith(encoder)
    assert yaml.load(result, Loader=DeclarationLoader)["brain"]["head"] == {
        "type": "q",
        "hidden": [8],
        "activation": "relu",
        "layer_norm": True,
        "dropout": 0.0,
    }
    migrate(tmp_path)
    assert path.read_text() == result


def test_keep_carriage_return_line_breaks(tmp_path):
    path = tmp_path / "brain.yml"
    path.write_bytes(b"brain:\r  head:\r    type: q\r    hidden: [8]\r")
    migrate(tmp_path)
    assert b"activation: relu\r    layer_norm: true\r    dropout: 0.0\r" in path.read_bytes()


def test_migrate_brain_wrappers_and_templates_once(tmp_path):
    pack = tmp_path / "pack"
    level = pack / "levels/L1"
    level.mkdir(parents=True)
    brain = pack / "brain.yaml"
    brain.write_bytes(b"brain:\r\n  head:  # action scores\r\n    type: q\r\n    hidden: [8]  # narrow\r\n")
    template = level / "network.yml"
    template.write_text(
        "# mixed declarations\n"
        "other: {head: {type: q, hidden: []}}\n"
        "---\n"
        "brain:\n"
        "  head: {type: q, hidden: [8], activation: elu}  # custom\n"
        "---\n"
        "brain:\n"
        "  head:\n"
        "    type: q\n"
        "    hidden:\n"
        "    - 128"
    )
    dueling = pack / "streams.yaml"
    other = "brain: {head: {type: dueling_q, layer_norm: false}}\n"
    dueling.write_text(other)

    migrate(tmp_path)
    first = {path: path.read_bytes() for path in (brain, template, dueling)}
    assert first[brain] == (
        b"brain:\r\n  head:  # action scores\r\n"
        b"    activation: relu\r\n    layer_norm: true\r\n    dropout: 0.0\r\n"
        b"    type: q\r\n    hidden: [8]  # narrow\r\n"
    )
    assert first[template].startswith(b"# mixed declarations\nother: {head: {type: q, hidden: []}}\n---\n")
    assert first[template].endswith(b"    hidden:\n    - 128")
    assert "activation: elu}  # custom" in template.read_text()
    _, custom, standard = yaml.safe_load_all(template.read_text())
    assert custom["brain"]["head"] == {"type": "q", "hidden": [8], "activation": "elu", "layer_norm": True, "dropout": 0.0}
    assert standard["brain"]["head"] == {"type": "q", "hidden": [128], "activation": "relu", "layer_norm": True, "dropout": 0.0}
    assert dueling.read_text() == other

    migrate(tmp_path)
    assert {path: path.read_bytes() for path in first} == first


def test_insert_fields_in_an_empty_flow_mapping():
    source = "arena: {} # otherwise empty"
    node = yaml.compose(source, Loader=yaml.SafeLoader).value[0][1]
    updated = insert_fields(source, node, {"cap": 3})
    assert updated == "arena: {cap: 3} # otherwise empty"


def test_migrate_uses_parsed_wrapper_keys(tmp_path):
    path = tmp_path / "pack.yml"
    path.write_text(r'"br\u0061in": {head: {type: q, hidden: [8]}}')
    migrate(tmp_path)
    assert yaml.safe_load(path.read_text())["brain"]["head"] == {
        "type": "q",
        "hidden": [8],
        "activation": "relu",
        "layer_norm": True,
        "dropout": 0.0,
    }


BLOCK = """\
brain:
  encoder:  # reads the observation
    type: flat_mlp
    hidden: []
    # Kept from an older pack.
    activation: relu  # never used
    dropout: 0.0
    layer_norm: false
  memory: {type: none}
  head:
    activation: relu
    layer_norm: true
    dropout: 0.0
    type: q
    hidden: []
"""
WITHOUT = """\
brain:
  encoder:  # reads the observation
    type: flat_mlp
    hidden: []
    # Kept from an older pack.
      # never used
  memory: {type: none}
  head:
    type: q
    hidden: []
"""


@pytest.mark.parametrize(
    "before,after",
    [
        (BLOCK, WITHOUT),
        (BLOCK.replace("\n", "\r\n"), WITHOUT.replace("\n", "\r\n")),
        (
            "brain: {head: {type: q, hidden: [], activation: relu, layer_norm: true, dropout: 0.0}}  # scores\n",
            "brain: {head: {type: q, hidden: []}}  # scores\n",
        ),
        (
            "brain: {head: {activation: relu, layer_norm: true, dropout: 0.0, type: q, hidden: []}}\n",
            "brain: {head: {type: q, hidden: []}}\n",
        ),
        ("brain: {encoder: {type: flat_mlp, hidden: [], dropout: 0.0}}\n", "brain: {encoder: {type: flat_mlp, hidden: []}}\n"),
    ],
    ids=["block", "carriage-returns", "flow", "settings-first", "encoder"],
)
def test_drop_the_settings_that_no_layer_uses(tmp_path, before, after):
    path = tmp_path / "brain.yaml"
    path.write_bytes(before.encode())
    migrate(tmp_path)
    assert path.read_bytes().decode() == after
    migrate(tmp_path)
    assert path.read_bytes().decode() == after


@pytest.mark.parametrize(
    "stacks",
    [
        "encoder: {type: flat_mlp, hidden: [8], activation: elu, dropout: 0.1, layer_norm: true}",
        "head: {type: q, hidden: [8], activation: elu, dropout: 0.1, layer_norm: true}",
        "head: {type: dueling_q, layer_norm: true, value_stream: {hidden: [], activation: relu}}",
        "encoder: {type: flat_mlp, hidden: []}, head: {type: q, hidden: []}",
    ],
    ids=["encoder", "head", "dueling", "migrated"],
)
def test_keep_the_settings_that_a_layer_or_a_stream_declares(tmp_path, stacks):
    path = tmp_path / "brain.yaml"
    path.write_text(f"brain: {{{stacks}}}\n")
    migrate(tmp_path)
    assert path.read_text() == f"brain: {{{stacks}}}\n"


def test_a_shared_setting_is_reported_and_not_removed(tmp_path):
    path = tmp_path / "brain.yaml"
    source = "brain:\n  head: {type: q, hidden: [], activation: &act relu}\n  encoder: {type: flat_mlp, hidden: [8], activation: *act}\n"
    path.write_text(source)
    with pytest.raises(ValueError, match="brain.yaml: .*Expand shared YAML aliases"):
        migrate(tmp_path)
    assert path.read_text() == source
