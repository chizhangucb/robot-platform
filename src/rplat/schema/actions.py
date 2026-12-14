"""Action spec and action chunks (ADR 0008), plus what a checkpoint needs to start."""
from __future__ import annotations

import hashlib
import json
from typing import Annotated

from pydantic import Field, model_validator

from rplat.schema.base import DeviceRole, FrozenMap, Model, Name, Ref, Sha256
from rplat.schema.vocab import ROTATION_WIDTHS, ActionReference, ActionSpace, RotationForm


class ActionPart(Model):
    """Consecutive components that drive one arm in one space."""

    arm: DeviceRole  # device role from the station snapshot
    space: ActionSpace
    reference: ActionReference  # delta: from the observed state the chunk was conditioned on
    units: Name
    components: Annotated[tuple[Name, ...], Field(min_length=1)]  # bare names, in column order
    rotation_form: RotationForm | None = None  # ee_pose only
    frame: str | None = None  # ee_pose only, a named frame from the snapshot, such as follower_left/base

    @model_validator(mode="after")
    def _ee_pose(self) -> "ActionPart":
        if self.space == "ee_pose":
            if self.rotation_form is None:
                raise ValueError("an ee_pose part needs a rotation_form")
            if not self.frame:
                raise ValueError("an ee_pose part needs a frame")
            width = 3 + ROTATION_WIDTHS[self.rotation_form]
            if len(self.components) != width:
                raise ValueError(
                    f"an ee_pose part in {self.rotation_form} has {width} components, got {len(self.components)}"
                )
        elif self.rotation_form is not None or self.frame is not None:
            raise ValueError("rotation_form and frame belong to ee_pose parts only")
        if any("/" in c for c in self.components):
            raise ValueError("component names are bare; the spec joins them as <role>/<name>")
        return self


class ActionSpec(Model):
    """A policy's statement of what its actions mean: one named component per column."""

    parts: Annotated[tuple[ActionPart, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _unique(self) -> "ActionSpec":
        seen: set[str] = set()
        for n in self.names:
            if n in seen:
                raise ValueError(f"duplicate action component {n!r}")
            seen.add(n)
        return self

    @property
    def names(self) -> list[str]:
        return [f"{p.arm}/{c}" for p in self.parts for c in p.components]

    @property
    def dim(self) -> int:
        return sum(len(p.components) for p in self.parts)

    @property
    def arms(self) -> list[str]:
        return list(dict.fromkeys(p.arm for p in self.parts))

    def canonical_json(self) -> str:
        """Sorted keys, no spaces, UTF-8: the exact bytes the sha256 is taken over (ADR 0007).

        Fields left at their default or null are left out, so adding an optional field later does not change the
        hash of any spec written before it.
        """
        body = self.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
        return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


class _Rows(Model):
    """``horizon`` rows of ``len(names)`` values, row major."""

    names: Annotated[tuple[Name, ...], Field(min_length=1)]
    horizon: Annotated[int, Field(ge=1)]
    dt: Annotated[float, Field(gt=0)]  # seconds between rows
    data: tuple[float, ...]

    @model_validator(mode="after")
    def _shape(self) -> "_Rows":
        if len(set(self.names)) != len(self.names):
            raise ValueError("duplicate component name in rows")
        if len(self.data) != self.horizon * len(self.names):
            raise ValueError(f"data has {len(self.data)} values, horizon x names is {self.horizon * len(self.names)}")
        return self

    def row(self, i: int) -> tuple[float, ...]:
        w = len(self.names)
        return self.data[i * w:(i + 1) * w]


class PredictedStates(_Rows):
    """States a policy predicts alongside a chunk (ADR 0007 ``PredictedStates``). Names are ``<role>/<name>``."""


class PredictedFrame(Model):
    """One camera frame a policy predicts (ADR 0007 ``PredictedFrame``), for the chunk's start + offset x dt."""

    model_config = {**Model.model_config, "ser_json_bytes": "base64", "val_json_bytes": "base64"}  # image bytes
    role: DeviceRole  # the camera role from the snapshot
    offset: Annotated[int, Field(ge=0)]
    dt: Annotated[float, Field(gt=0)] | None = None  # seconds per offset (ADR 0007); None: the chunk's dt
    format: Name  # jpeg, png
    data: Annotated[bytes, Field(min_length=1)]


class ActionChunk(_Rows):
    """The next few actions from one policy call. Columns are the action spec's names.

    A policy with capability ``predicted_futures`` also returns what it expects to see; the station writes them to
    the raw file under the policy call (ADR 0007), so they are stored with the episode.
    """

    predicted_states: PredictedStates | None = None
    predicted_frames: tuple[PredictedFrame, ...] = ()


class ObservationPart(Model):
    """One input a policy reads, such as a camera or an arm's joint state."""

    key: Name  # our name, such as cam_top or follower_left/joint_states
    kind: Name  # image, joint_state, language, ... (open: new sensor kinds need no change here)
    role: DeviceRole | None = None  # device role from the snapshot, when it comes from a device
    shape: tuple[Annotated[int, Field(ge=0)], ...] = ()  # one sample
    # samples per call, oldest first (capability ``history``). Above 1 the array is (history, *shape)
    history: Annotated[int, Field(ge=1)] = 1
    # seconds between those samples; None: one control period (the checkpoint's execution dt)
    history_dt: Annotated[float, Field(gt=0)] | None = None


class ExecutionSettings(Model):
    """Everything a checkpoint needs to run the way it was evaluated (ADR 0008). Missing any: it does not start."""

    action_spec: ActionSpec
    action_spec_sha256: Sha256
    observation_spec: Annotated[tuple[ObservationPart, ...], Field(min_length=1)]
    horizon: Annotated[int, Field(ge=1)]
    steps_per_call: Annotated[int, Field(ge=1)]
    dt: Annotated[float, Field(gt=0)]
    norm_stats_id: Ref("ns") | None  # always stated; None only for a policy that reads raw values (scripted)
    key_map: FrozenMap(str)  # our component or observation name -> the policy's own key
    server_version: str | None = None  # remote policies: the openpi commit or GR00T tag it was built for
    extra: FrozenMap() = {}  # ensembling, blending and other adapter settings

    @model_validator(mode="after")
    def _consistent(self) -> "ExecutionSettings":
        if self.action_spec.sha256() != self.action_spec_sha256:
            raise ValueError("action_spec_sha256 does not match the action spec")
        if self.steps_per_call > self.horizon:
            raise ValueError("steps_per_call cannot exceed the horizon")
        return self
