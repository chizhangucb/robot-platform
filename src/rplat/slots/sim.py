"""Simulation slots: simulator (physics) and renderer (images)."""
from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any

from rplat.slots.base import Adapter

if TYPE_CHECKING:
    import numpy as np

    from rplat.slots.hardware import Robot


class Simulator(Adapter, abc.ABC):
    """Physics engine that builds a Robot from a scene description (rplat.twin)."""

    KNOWN_CAPABILITIES = frozenset({"params", "rollout"})
    CAPABILITY_METHODS = {"params": ("param_names", "set_params"), "rollout": ("rollout_joints",)}

    @abc.abstractmethod
    def example_scene(self) -> Any:
        """A small scene this simulator builds, for its conformance test and demos."""
    @abc.abstractmethod
    def build(self, scene: Any) -> "Robot":
        """A virtual robot in ``scene``. It moves nothing real, so it says ``FAKE = True``."""
    def param_names(self, robot: "Robot") -> tuple[str, ...]:
        """Physical parameters ``set_params`` takes (masses, friction, gains). Capability ``params``."""
        raise self._unsupported("params")
    def set_params(self, robot: "Robot", params: dict[str, float]) -> None:
        """Set parameters by name. Unknown name: KeyError. Capability ``params``."""
        raise self._unsupported("params")
    def rollout_joints(self, scene: Any, params: dict[str, float], commands: "np.ndarray",
                       q0: "np.ndarray", dt: float) -> "np.ndarray":
        """Open-loop replay of commands; one joint row per command, same inputs same output (system ID).
        Capability ``rollout``."""
        raise self._unsupported("rollout")


class Renderer(Adapter, abc.ABC):
    """Draws camera images from sim state (L1, L2: engine renderer; L3: photoreal)."""

    KNOWN_CAPABILITIES = frozenset({"depth", "photoreal"})
    FLAG_ONLY_CAPABILITIES = frozenset({"photoreal"})
    CAPABILITY_METHODS = {"depth": ("render_depth",)}

    @abc.abstractmethod
    def example_robot(self) -> "Robot":
        """Something this renderer can draw, for its conformance test."""
    @abc.abstractmethod
    def cameras(self, robot: "Robot") -> tuple[str, ...]: ...
    @abc.abstractmethod
    def render(self, robot: "Robot", camera: str, width: int, height: int) -> "np.ndarray":
        """HxWx3 uint8. Unknown camera: KeyError."""
    def render_depth(self, robot: "Robot", camera: str, width: int, height: int) -> "np.ndarray":
        """HxW float32 meters. Capability ``depth``."""
        raise self._unsupported("depth")
