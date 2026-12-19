"""An object's program name and a decision's name are independently authored."""

import torch


def test_custom_item_verbs_masking_and_dispatch(object_env, catalog_data):
    apple = next(it for it in catalog_data["item_types"] if it["id"] == "apple")
    apple["programs"].update(mark=[{"modify": "money", "value": "money + 1.0"}], inspect=[{"modify": "money", "value": "money + 2.0"}])
    catalog_data["actions"].extend(
        [
            dict(name="OPEN", description=None, run="mark", source=dict(type="ground", at="here"), where="true"),
            dict(name="REVIEW", description=None, run="inspect", source=dict(type="collection", path="bag", slot=None), where="true"),
        ]
    )
    env = object_env(catalog=catalog_data)
    handler = env.item_handler
    env.positions[1, :] = 1
    ids = [env.action_ids["OPEN"], env.action_ids["REVIEW"]]
    assert env.get_action_masks()[:, ids].tolist() == [[True, False], [False, False]]
    assert handler.execute("OPEN", world=0, current_tick=1)
    assert not handler.execute("OPEN", world=1, current_tick=1)
    assert handler.execute("GET", world=0, current_tick=2)
    assert env.get_action_masks()[:, ids].tolist() == [[False, True], [False, False]]
    assert handler.execute("REVIEW", world=0, current_tick=3)
    torch.testing.assert_close(env.vfs_registry.get("money", reader="engine"), torch.tensor([3.0, 0.0]))
