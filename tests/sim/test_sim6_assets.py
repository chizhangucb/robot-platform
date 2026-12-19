"""Assets match their pinned hashes; a changed, unpinned or missing asset is refused."""

import json
import shutil

import pytest

from rplat import assets
from rplat.adapters.robot.sim6 import ASSET, Sim6Arm


def test_every_asset_is_pinned_and_every_pin_matches_its_file():
    on_disk = assets.current()
    assert on_disk and on_disk == assets.pins(), "update src/rplat/assets/pins.json (python -m rplat.assets)"
    for name in on_disk:
        assert assets.asset_path(name).is_file()


def test_pins_file_is_plain_sha256_json():
    pins = json.loads(assets.PINS_FILE.read_text(encoding="utf-8"))
    assert all(len(h) == 64 and set(h) <= set("0123456789abcdef") for h in pins.values())


def test_a_changed_asset_is_refused_naming_both_hashes(tmp_path):
    shutil.copy(assets.HERE / ASSET, tmp_path / ASSET)
    assert assets.asset_path(ASSET, tmp_path) == tmp_path / ASSET
    (tmp_path / ASSET).write_text((tmp_path / ASSET).read_text() + "\n<!-- edited -->\n")
    with pytest.raises(assets.AssetMismatch) as e:
        assets.asset_path(ASSET, tmp_path)
    assert assets.pins()[ASSET] in str(e.value)


def test_an_unpinned_or_missing_asset_is_refused(tmp_path):
    (tmp_path / "extra.xml").write_text("<mujoco/>")
    with pytest.raises(assets.AssetMismatch, match="no pinned hash"):
        assets.asset_path("extra.xml", tmp_path)
    with pytest.raises(assets.AssetMismatch, match="missing"):
        assets.asset_path(ASSET, tmp_path)


def test_the_robot_will_not_build_from_a_changed_cell(tmp_path):
    shutil.copy(assets.HERE / ASSET, tmp_path / ASSET)
    (tmp_path / ASSET).write_text((tmp_path / ASSET).read_text().replace('kp="40"', 'kp="400"'))
    with pytest.raises(assets.AssetMismatch):
        Sim6Arm(asset_root=tmp_path)


def test_the_cell_is_written_here_not_copied():
    """No mesh files and no include: the cell is primitives only, so nothing third-party rides along."""
    text = (assets.HERE / ASSET).read_text()
    assert "<mesh" not in text and "<include" not in text and "Written for rplat" in text
