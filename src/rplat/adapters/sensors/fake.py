"""In-memory sensors: one camera and one force-torque sensor with a deterministic signal."""
from __future__ import annotations

from rplat.slots import ModalitySpec, SensorSample, Sensors, register


@register("sensors", "fake")
class FakeSensors(Sensors):
    """A 48x64 camera and a 6-axis force-torque sensor. Tests only."""

    CAPABILITIES = frozenset({"reference_image"})
    FAKE = True

    def __init__(self):
        self._open = False
        self._n = 0

    def modalities(self) -> tuple[ModalitySpec, ...]:
        return (
            ModalitySpec("cam_top", "image", (48, 64, 3), "uint8", 30.0, serial="fake-cam-0001", role="cam_top"),
            ModalitySpec("ft_wrist", "force_torque", (6,), "float32", 100.0, serial="fake-ft-0001", role="ft_wrist"),
        )

    def open(self) -> None:
        self._open = True

    def close(self) -> None:
        self._open = False

    def read(self) -> dict[str, SensorSample]:
        import numpy as np

        if not self._open:
            raise RuntimeError("sensors are not open")
        self._n += 1
        t = 1_000_000_000 + self._n * 10_000_000
        img = np.full((48, 64, 3), self._n % 256, dtype=np.uint8)
        ft = np.linspace(0, 1, 6, dtype=np.float32) * self._n
        return {"cam_top": SensorSample("cam_top", t, t + 1_000_000, img),
                "ft_wrist": SensorSample("ft_wrist", t, t + 200_000, ft)}

    def reference_image(self, key: str) -> bytes:
        kinds = {m.key: m.kind for m in self.modalities()}
        if kinds.get(key) != "image":
            raise KeyError(f"{key!r} is not a camera")
        return b"fake-reference-" + key.encode()
