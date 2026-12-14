import numpy as np

from rplat.twin import gates
from rplat.twin.scene import Scene


def upgrade(scene: Scene, level: str) -> Scene:
    """The scene as it would stand with the evidence an L2 or L3 twin needs, for tests."""
    raw = {k: v.model_dump(mode="json") for k, v in scene.values.items()}
    for k, v in raw.items():
        sec = k.split(".", 1)[0]
        tag = {"geometry": "scan", "physics": "measured", "cameras": "calibration", "visual": "capture"}[sec]
        if level == "L3" and sec == "physics":
            tag = "identified"
        v["source"] = {"tag": tag, "ref": f"test-{tag}"}
    if level == "L3":
        raw["visual.splat.digest"] = {"value": "abc", "source": {"tag": "capture", "ref": "test-capture"}}
    return Scene.build(scene.twin_of, raw)


def good_geom(scene, off=0.001):
    """A reference that covers every measured geometry value, each off by ``off``."""
    out = {}
    for k, v in scene.section("geometry").items():
        out[k] = [x + off for x in v.value] if isinstance(v.value, tuple) else v.value + off
    return out


def run_all(scene, state, image=True):
    d = scene.digest()
    state.record(gates.geometry_gate(scene, good_geom(scene), 0.002), d)
    state.record(gates.contact_gate(scene, [0.1] * 6, [0.101] * 6, 0.01), d)
    if image:
        img = np.full((4, 4, 3), 100, np.uint8)
        views = {c: (img, img + 2) for c in ("overhead", "front", "wrist")}
        state.record(gates.image_gate(scene, views, 0.05), d)
