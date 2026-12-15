"""bc_mlp: a small behaviour cloning MLP in numpy. One arm's joint state in, a chunk of absolute joint positions out.

The network reads the arm's measured joints, normalized with the mean and std of a dataset revision's norm stats
(A03), and predicts the next ``horizon`` commanded actions as offsets from that state, scaled by the action std.
The policy adds the offsets back, so every row it returns is an absolute joint position in the arm's own joint
order (ADR 0008). It keeps no state between calls.

The artifact is one file, written byte for byte the same for the same weights (no timestamps, no paths):

    MAGIC (8 bytes) | header length (8 bytes, little endian) | header (canonical JSON, UTF-8) | arrays

The header names the arm, joints, horizon, dt, layer sizes, every array's shape and place, the normalization it
was trained with (``norm``: the stats id, the stats artifact's digest and the numbers) and the training provenance
(``meta``: revision, recipe, seed, execution settings). Arrays are float64 little endian, in header order, and the
file ends exactly where the last one does. ``read_artifact`` refuses anything else with the reason named.

``load(None)`` builds an untrained network from ``seed`` with identity normalization: what the conformance test
runs, never a checkpoint a station starts (a checkpoint always names its artifact).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from typing import Any

from rplat.slots import Policy, PolicyInput, check_input, register

MAGIC = b"RPLATBC1"
FORMAT = "rplat.bc_mlp"
FORMAT_VERSION = 1
SO101_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
HEADER_KEYS = frozenset({"format", "version", "arm", "joints", "units", "horizon", "dt", "activation", "layers",
                         "arrays", "norm", "meta"})
NORM_KEYS = frozenset({"stats_id", "stats_digest", "state_mean", "state_std", "action_std", "action_min", "action_max"})
#: the untrained default's action range: wide enough to clip nothing
OPEN_RANGE = 1e9
MAX_HEADER = 16 * 1024 * 1024


def canonical(obj: Any) -> bytes:
    """Sorted keys, no spaces, UTF-8, floats as Python's shortest round-trip repr: the same object, the same bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _finite_list(v: Any, n: int, what: str, positive: bool = False) -> list[float]:
    if not isinstance(v, list) or len(v) != n:
        raise ValueError(f"{what} must be a list of {n} numbers")
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError(f"{what} holds a value that is not a finite number: {x!r}")
        if positive and x <= 0:
            raise ValueError(f"{what} holds a value <= 0: {x!r}")
        out.append(float(x))
    return out


def check_header(h: Any) -> dict[str, Any]:
    """The header, checked field by field. Anything missing, extra or out of range is refused, never defaulted."""
    if not isinstance(h, dict):
        raise ValueError("the artifact header is not a mapping")
    missing, extra = sorted(HEADER_KEYS - set(h)), sorted(set(h) - HEADER_KEYS)
    if missing or extra:
        raise ValueError(f"the artifact header has missing keys {missing} and unknown keys {extra}")
    if h["format"] != FORMAT or h["version"] != FORMAT_VERSION:
        raise ValueError(f"not a {FORMAT} v{FORMAT_VERSION} artifact: {h['format']!r} v{h['version']!r}")
    if not isinstance(h["arm"], str) or not h["arm"] or "/" in h["arm"]:
        raise ValueError(f"arm must be a bare role, got {h['arm']!r}")
    joints = h["joints"]
    if (not isinstance(joints, list) or not joints or len(set(joints)) != len(joints)
            or not all(isinstance(j, str) and j and "/" not in j for j in joints)):
        raise ValueError("joints must name each joint once, bare names")
    if not isinstance(h["units"], str) or not h["units"]:
        raise ValueError("units must be named")
    hz = h["horizon"]
    if isinstance(hz, bool) or not isinstance(hz, int) or hz < 1:
        raise ValueError(f"horizon must be a whole number >= 1, got {hz!r}")
    dt = h["dt"]
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not (math.isfinite(dt) and dt > 0):
        raise ValueError(f"dt must be a finite number > 0, got {dt!r}")
    if h["activation"] != "tanh":
        raise ValueError(f"activation must be tanh, got {h['activation']!r}")
    n = len(joints)
    layers = h["layers"]
    if (not isinstance(layers, list) or len(layers) < 1
            or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in layers)):
        raise ValueError("layers must list the hidden sizes, whole numbers >= 1")
    norm = h["norm"]
    if not isinstance(norm, dict) or set(norm) != NORM_KEYS:
        raise ValueError(f"norm must have exactly {sorted(NORM_KEYS)}")
    _finite_list(norm["state_mean"], n, "norm.state_mean")
    _finite_list(norm["state_std"], n, "norm.state_std", positive=True)
    _finite_list(norm["action_std"], n, "norm.action_std", positive=True)
    lo = _finite_list(norm["action_min"], n, "norm.action_min")
    hi = _finite_list(norm["action_max"], n, "norm.action_max")
    if any(a > b for a, b in zip(lo, hi)):
        raise ValueError("norm.action_min is above norm.action_max for some joint")
    for k in ("stats_id", "stats_digest"):
        if norm[k] is not None and not (isinstance(norm[k], str) and norm[k]):
            raise ValueError(f"norm.{k} must be a string or null")
    if (norm["stats_id"] is None) != (norm["stats_digest"] is None):
        raise ValueError("norm.stats_id and norm.stats_digest are both set or both null")
    if not isinstance(h["meta"], dict):
        raise ValueError("meta must be a mapping")
    sizes = [n, *layers, hz * n]
    want = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        want += [(f"W{i}", [a, b]), (f"b{i}", [b])]
    arrays = h["arrays"]
    if not isinstance(arrays, list) or len(arrays) != len(want):
        raise ValueError(f"arrays must list {len(want)} arrays for layers {sizes}")
    offset = 0
    for got, (name, shape) in zip(arrays, want):
        if not isinstance(got, dict) or set(got) != {"name", "shape", "offset"}:
            raise ValueError("each array entry has exactly name, shape and offset")
        if got["name"] != name or got["shape"] != shape or got["offset"] != offset:
            raise ValueError(f"array {got.get('name')!r} is not {name} of shape {shape} at offset {offset}")
        offset += 8 * math.prod(shape)
    return h


def pack(header: Mapping[str, Any], arrays: Sequence[Any]) -> bytes:
    """The artifact bytes for ``header`` (with ``arrays`` entries filled in here) and the weight arrays."""
    import numpy as np

    h = dict(header)
    entries, offset, body = [], 0, []
    names = []
    for i in range(len(arrays) // 2):
        names += [f"W{i}", f"b{i}"]
    for name, a in zip(names, arrays):
        a = np.ascontiguousarray(np.asarray(a, dtype="<f8"))
        if not np.all(np.isfinite(a)):
            raise ValueError(f"array {name} holds NaN or infinity: not written")
        entries.append({"name": name, "shape": list(a.shape), "offset": offset})
        offset += a.nbytes
        body.append(a.tobytes())
    h["arrays"] = entries
    check_header(h)
    head = canonical(h)
    return MAGIC + struct.pack("<Q", len(head)) + head + b"".join(body)


def read_artifact(data: bytes) -> tuple[dict[str, Any], list[Any]]:
    """Header and arrays of artifact bytes. Refuses a wrong magic, a bad header, a short or long body, NaN."""
    import numpy as np

    if not isinstance(data, (bytes, bytearray)) or len(data) < 16 or data[:8] != MAGIC:
        raise ValueError(f"not a {FORMAT} artifact (bad magic)")
    (hlen,) = struct.unpack("<Q", data[8:16])
    if hlen > MAX_HEADER or 16 + hlen > len(data):
        raise ValueError("the artifact header length is out of range")
    try:
        h = json.loads(data[16:16 + hlen].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"the artifact header is not JSON: {e}") from None
    check_header(h)
    body = data[16 + hlen:]
    arrays = []
    for e in h["arrays"]:
        n = 8 * math.prod(e["shape"])
        chunk = body[e["offset"]:e["offset"] + n]
        if len(chunk) != n:
            raise ValueError(f"the artifact is short: array {e['name']} is cut off")
        a = np.frombuffer(chunk, dtype="<f8").reshape(e["shape"]).astype(np.float64)
        if not np.all(np.isfinite(a)):
            raise ValueError(f"array {e['name']} holds NaN or infinity")
        arrays.append(a)
    end = h["arrays"][-1]["offset"] + 8 * math.prod(h["arrays"][-1]["shape"])
    if len(body) != end:
        raise ValueError(f"the artifact has {len(body) - end} bytes past its last array")
    return h, arrays


def init_weights(sizes: Sequence[int], seed: int) -> list[Any]:
    """Seeded weights: scaled normal (Glorot) matrices and zero biases."""
    import numpy as np

    rng = np.random.default_rng(seed)
    out = []
    for a, b in zip(sizes, sizes[1:]):
        out.append(rng.normal(0.0, math.sqrt(2.0 / (a + b)), size=(a, b)))
        out.append(np.zeros(b))
    return out


def forward(arrays: Sequence[Any], x: Any) -> Any:
    """The network on a batch ``x`` (rows, inputs): tanh on every hidden layer, linear output."""
    import numpy as np

    h = x
    last = len(arrays) // 2 - 1
    for i in range(last + 1):
        h = h @ arrays[2 * i] + arrays[2 * i + 1]
        if i < last:
            h = np.tanh(h)
    return h


@register("policy", "bc_mlp")
class BcMlpPolicy(Policy):
    """Behaviour cloning MLP in numpy: one arm's joints in, a chunk of absolute joint positions out."""

    CAPABILITIES = frozenset({"chunks", "save"})

    def __init__(self, arm: str = "follower", joints: Sequence[str] = SO101_JOINTS, horizon: int = 10,
                 dt: float = 1 / 30, hidden: Sequence[int] = (64, 64), seed: int = 0, units: str = "rad"):
        n = len(joints)
        header = {"format": FORMAT, "version": FORMAT_VERSION, "arm": arm, "joints": list(joints), "units": units,
                  "horizon": horizon, "dt": dt, "activation": "tanh", "layers": list(hidden), "arrays": [],
                  "norm": {"stats_id": None, "stats_digest": None, "state_mean": [0.0] * n, "state_std": [1.0] * n,
                           "action_std": [1.0] * n, "action_min": [-OPEN_RANGE] * n, "action_max": [OPEN_RANGE] * n},
                  "meta": {"untrained_seed": seed}}
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be a whole number, got {seed!r}")
        self._defaults = header
        self._set(header, init_weights([n, *hidden, horizon * n], seed), None)

    def _set(self, header: dict[str, Any], arrays: list[Any], sha: str | None) -> None:
        import numpy as np

        h = dict(header)
        h["arrays"] = h.get("arrays") or []
        if not h["arrays"]:
            check_header({**h, "arrays": pack_entries(h, arrays)})
        else:
            check_header(h)
        self.header = h
        self.arm, self.joints, self.units = h["arm"], tuple(h["joints"]), h["units"]
        self.horizon, self.dt = int(h["horizon"]), float(h["dt"])
        self.arrays = [np.asarray(a, dtype=np.float64) for a in arrays]
        n = len(self.joints)
        self._mu = np.asarray(h["norm"]["state_mean"], dtype=np.float64)
        self._sd = np.asarray(h["norm"]["state_std"], dtype=np.float64)
        self._asd = np.asarray(h["norm"]["action_std"], dtype=np.float64)
        self._amin = np.asarray(h["norm"]["action_min"], dtype=np.float64)
        self._amax = np.asarray(h["norm"]["action_max"], dtype=np.float64)
        self._shape = (self.horizon, n)
        #: sha256 of the artifact bytes loaded, None for the untrained default
        self.artifact_sha256 = sha
        self._names = None

    @property
    def state_key(self) -> str:
        return f"{self.arm}/joint_states"

    @property
    def norm_stats_id(self) -> str | None:
        return self.header["norm"]["stats_id"]

    def observation_spec(self):
        from rplat.schema import ObservationPart

        return (ObservationPart(key=self.state_key, kind="joint_state", role=self.arm, shape=(len(self.joints),)),)

    def action_spec(self):
        from rplat.schema import ActionPart, ActionSpec

        return ActionSpec(parts=[ActionPart(arm=self.arm, space="joint_position", reference="absolute",
                                            units=self.units, components=self.joints)])

    def load(self, artifact_path: str | None) -> None:
        if artifact_path is None:
            d = self._defaults
            n = len(d["joints"])
            self._set(d, init_weights([n, *d["layers"], d["horizon"] * n], d["meta"]["untrained_seed"]), None)
            return
        with open(artifact_path, "rb") as f:
            data = f.read()
        self.load_bytes(data)

    def load_bytes(self, data: bytes) -> None:
        """Load an artifact from its bytes (read once, hashed as read)."""
        header, arrays = read_artifact(data)
        self._set(header, arrays, hashlib.sha256(data).hexdigest())

    def to_bytes(self) -> bytes:
        return pack({k: v for k, v in self.header.items() if k != "arrays"} | {"arrays": []}, self.arrays)

    def save(self, path: str) -> None:
        """Write the artifact whole or not at all: a temporary file next to ``path``, then an atomic rename. A
        failed write leaves whatever was at ``path`` before."""
        import os
        import tempfile

        data = self.to_bytes()
        d = os.path.dirname(os.path.abspath(path))
        fd, tmp = tempfile.mkstemp(prefix=".bcmlp-", dir=d)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    def reset(self) -> None:
        """Nothing carries over between calls: the network has no state."""

    def infer(self, inp: PolicyInput):
        import numpy as np

        from rplat.schema import ActionChunk

        check_input(self.observation_spec(), inp)
        s = np.asarray(inp.observations[self.state_key], dtype=np.float64)
        y = forward(self.arrays, ((s - self._mu) / self._sd)[None, :])[0].reshape(self._shape)
        rows = s[None, :] + y * self._asd[None, :]
        if not np.all(np.isfinite(rows)):
            raise ValueError("the network gave NaN or infinity")
        rows = np.clip(rows, self._amin, self._amax)  # never past what the expert commanded in training
        if self._names is None:
            self._names = tuple(self.action_spec().names)
        return ActionChunk(names=self._names, horizon=self.horizon, dt=self.dt, data=tuple(rows.ravel().tolist()))


def pack_entries(header: Mapping[str, Any], arrays: Sequence[Any]) -> list[dict[str, Any]]:
    """The ``arrays`` header entries for these arrays, in order."""
    out, offset = [], 0
    for i, a in enumerate(arrays):
        shape = list(getattr(a, "shape", ()))
        out.append({"name": f"{'W' if i % 2 == 0 else 'b'}{i // 2}", "shape": shape, "offset": offset})
        offset += 8 * math.prod(shape)
    return out
