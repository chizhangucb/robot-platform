"""In-memory data source: short scripted episodes with actions and rights."""
from __future__ import annotations

from collections.abc import Iterator

from rplat.slots import DataSource, SourceEpisode, SourceFrame, register

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


@register("data_source", "fake")
class FakeDataSource(DataSource):
    """Generates ``count`` five-frame sim episodes. Tests only."""

    CAPABILITIES = frozenset({"actions", "rights"})
    FAKE = True

    def __init__(self, count: int = 3, arm: str = "follower"):
        self.count = count
        self.arm = arm

    def episodes(self, limit: int) -> Iterator[SourceEpisode]:
        import numpy as np

        names = tuple(f"{self.arm}/{j}" for j in JOINTS)
        for e in range(min(limit, self.count)):
            frames = []
            for i in range(5):
                q = np.full(6, 0.1 * i + e, dtype=np.float32)
                frames.append(SourceFrame(time_ns=1_000_000_000 + i * 33_333_333,
                                          observations={f"{self.arm}/joint_states": q},
                                          control_source="scripted_skill",
                                          action=tuple(float(x) + 0.1 for x in q)))
            yield SourceEpisode(source="sim", frames=tuple(frames), action_names=names, task="fake_reach",
                                rights={"license": "internal", "origin": "rplat fake data source"})
