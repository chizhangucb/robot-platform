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
