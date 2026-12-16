"""LeRobot policies (ACT, Diffusion, SmolVLA) through the optional ``lerobot`` extra (``uv sync --extra lerobot``).

Three adapters share one class here: ``lerobot_act``, ``lerobot_diffusion`` and ``lerobot_smolvla``. ``lerobot`` and
``torch`` are imported inside methods only, so discovery and ``rplat doctor`` list them (with what they need) on a
machine without the extra, and their conformance test skips naming the missing package.

What a policy reads and writes (ADR 0008):

- in: one arm's measured joints (``<arm>/joint_states``), the cameras named by ``cameras`` (``(rows, cols, 3)`` uint8
  each) and, for SmolVLA, the instruction. Diffusion reads ``n_obs_steps`` joint samples (capability ``history``).
- out: a chunk of absolute joint positions in the arm's own joint order. The network predicts each row as an offset
  from the newest measured state over the action std, the way ``bc_mlp`` does, so every number it is normalized with
  comes from the dataset revision's norm stats (A03): state mean and std, action std, and the action range the
  expert used, which no row goes past.

LeRobot's ACT and Diffusion need a camera or an environment state. The training view carries no images today (A01),
so with no camera the arm's joints are given as both ``observation.state`` and ``observation.environment_state``.
Inference is deterministic: ACT runs its decoder with the zero latent, Diffusion (DDIM) and SmolVLA (flow
matching) start from noise drawn from the artifact's own ``seed`` on every call. Everything runs on the CPU here.

The artifact is one file, like ``bc_mlp``'s:

    MAGIC (8 bytes) | header length (8 bytes, little endian) | header (canonical JSON) | weights (safetensors)

The header names the kind, arm, joints, units, cameras, ``dt``, the model settings (a fixed list per kind, so a
header can never set anything else on LeRobot's config), the sampling ``seed``, the normalization (``norm``: stats
id, stats digest and the numbers), the training provenance (``meta``) and the weights' sha256 and length.

No silent fallback init (PLAN.md section 6, preflight). LeRobot's own ``from_pretrained`` loads weights with
``strict=False``: a tensor missing from the file keeps the model's random init and only a log line says so. Here
the weights must name exactly the model's tensors with the model's shapes and dtypes, every value finite, and are
loaded with ``strict=True``; anything else refuses the artifact with the tensors named (``check_weights``,
``preflight``). Backbones are never downloaded at build (``pretrained_backbone_weights`` is None): every weight a
checkpoint runs with is in its artifact. ``load(None)`` builds an untrained network from ``seed`` with identity
normalization and reports ``artifact_sha256`` None: what the conformance test runs, never a checkpoint a station
starts.

SmolVLA reads its VLM backbone's config and tokenizer, and for ``load(None)`` its weights, through Hugging Face's
cache. It is listed unavailable until the backbone is in the local cache
(``huggingface-cli download HuggingFaceTB/SmolVLM2-500M-Video-Instruct``, about 1 GB), so its conformance test skips
naming that need rather than reaching for the network.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from rplat.adapters.policy.bc_mlp import OPEN_RANGE, SO101_JOINTS, _finite_list, canonical
from rplat.slots import Policy, PolicyInput, check_input, register

MAGIC = b"RPLATLR1"
FORMAT = "rplat.lerobot"
FORMAT_VERSION = 1
SUFFIX = ".rplerobot"
MAX_HEADER = 16 * 1024 * 1024
HEADER_KEYS = frozenset({"format", "version", "kind", "arm", "joints", "units", "cameras", "dt", "model", "seed",
                         "norm", "weights", "meta"})
NORM_KEYS = frozenset({"stats_id", "stats_digest", "state_mean", "state_std", "action_std", "action_min", "action_max"})
SMOLVLA_BACKBONE = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

#: the settings a header (or a recipe) may give each kind, with their defaults: small enough to train on a CPU
MODEL_DEFAULTS: dict[str, dict[str, Any]] = {
    "act": {"chunk_size": 20, "dim_model": 128, "n_heads": 4, "dim_feedforward": 512, "n_encoder_layers": 2,
            "n_decoder_layers": 1, "n_vae_encoder_layers": 2, "latent_dim": 32, "use_vae": True, "kl_weight": 10.0,
            "dropout": 0.1, "vision_backbone": "resnet18"},
    "diffusion": {"n_obs_steps": 2, "horizon": 16, "n_action_steps": 8, "down_dims": [64, 128], "kernel_size": 5,
                  "n_groups": 8, "diffusion_step_embed_dim": 64, "num_train_timesteps": 100,
                  "num_inference_steps": 10, "prediction_type": "epsilon", "vision_backbone": "resnet18"},
    "smolvla": {"chunk_size": 50, "n_action_steps": 50, "vlm_model_name": SMOLVLA_BACKBONE,
                "tokenizer_max_length": 48, "num_steps": 10},
}
_INTS = {"chunk_size", "dim_model", "n_heads", "dim_feedforward", "n_encoder_layers", "n_decoder_layers",
         "n_vae_encoder_layers", "latent_dim", "n_obs_steps", "horizon", "n_action_steps", "kernel_size", "n_groups",
         "diffusion_step_embed_dim", "num_train_timesteps", "num_inference_steps", "tokenizer_max_length",
         "num_steps"}
_FLOATS = {"kl_weight": (0.0, None), "dropout": (0.0, 1.0)}
_CHOICES = {"vision_backbone": ("resnet18", "resnet34"), "prediction_type": ("epsilon", "sample"),
            "vlm_model_name": (SMOLVLA_BACKBONE,), "use_vae": (True, False)}
MAX_INT = 1 << 16


def check_model(kind: str, model: Mapping[str, Any] | None) -> dict[str, Any]:
    """The model settings for ``kind``, defaults filled in. An unknown kind or key, or a bad value, is refused by
    name. LeRobot checks its config again when the policy is built."""
    if kind not in MODEL_DEFAULTS:
        raise ValueError(f"unknown LeRobot policy kind {kind!r}; known: {sorted(MODEL_DEFAULTS)}")
    if model is None:
        model = {}
    if not isinstance(model, Mapping):
        raise ValueError("model settings are a mapping")
    allowed = MODEL_DEFAULTS[kind]
    unknown = sorted(set(model) - set(allowed))
    if unknown:
        raise ValueError(f"unknown {kind} model setting(s) {unknown}; {kind} takes {sorted(allowed)}")
    m = {**allowed, **dict(model)}
    for k, v in m.items():
        if k in _INTS:
            if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= MAX_INT:
                raise ValueError(f"model setting {k} must be a whole number 1 to {MAX_INT}, got {v!r}")
        elif k in _FLOATS:
            lo, hi = _FLOATS[k]
            if (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < lo
                    or (hi is not None and v >= hi)):
                raise ValueError(f"model setting {k} must be a finite number in [{lo}, {hi or 'inf'}), got {v!r}")
            m[k] = float(v)
        elif k in _CHOICES:
            if not any(v is c or (type(v) is type(c) and v == c) for c in _CHOICES[k]):
                raise ValueError(f"model setting {k} must be one of {list(_CHOICES[k])}, got {v!r}")
        elif k == "down_dims":
            if (not isinstance(v, (list, tuple)) or not v
                    or not all(isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= MAX_INT for x in v)):
                raise ValueError(f"model setting down_dims must list whole numbers 1 to {MAX_INT}, got {v!r}")
            m[k] = list(v)
    if kind == "act" and m["dim_model"] % m["n_heads"]:
        raise ValueError(f"dim_model {m['dim_model']} must be a multiple of n_heads {m['n_heads']}")
    if kind == "diffusion":
        if m["horizon"] % (2 ** len(m["down_dims"])):
            raise ValueError(f"horizon {m['horizon']} must be a multiple of 2 ** len(down_dims)")
        if m["n_action_steps"] > m["horizon"] - m["n_obs_steps"] + 1:
            raise ValueError("n_action_steps must be at most horizon - n_obs_steps + 1")
        if m["num_inference_steps"] > m["num_train_timesteps"]:
            raise ValueError("num_inference_steps must be at most num_train_timesteps")
    if kind == "smolvla" and m["n_action_steps"] > m["chunk_size"]:
        raise ValueError("n_action_steps must be at most chunk_size")
    return m


def rows_per_call(kind: str, model: Mapping[str, Any]) -> int:
    """Rows in each chunk the policy returns."""
    return int(model["n_action_steps"] if kind in ("diffusion", "smolvla") else model["chunk_size"])


def obs_steps(kind: str, model: Mapping[str, Any]) -> int:
    return int(model["n_obs_steps"]) if kind == "diffusion" else 1


def _check_cameras(cams: Any) -> list[dict[str, Any]]:
    if not isinstance(cams, list):
        raise ValueError("cameras must be a list")
    out, seen = [], set()
    for c in cams:
        if not isinstance(c, dict) or set(c) != {"role", "shape"}:
            raise ValueError("each camera is {role, shape}")
        role, shape = c["role"], c["shape"]
        if not isinstance(role, str) or not role or "/" in role or role in seen:
            raise ValueError(f"camera roles are bare names, each once: {role!r}")
        if (not isinstance(shape, list) or len(shape) != 3 or shape[2] != 3
                or not all(isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= 4096 for x in shape)):
            raise ValueError(f"camera {role} shape must be [rows, cols, 3], got {shape!r}")
        seen.add(role)
        out.append({"role": role, "shape": list(shape)})
    return out


def _camera_list(cameras: Any) -> Any:
    """Cameras as the header states them; anything that is not a list of {role, shape} is passed on for
    ``check_header`` to refuse by name."""
    if isinstance(cameras, (list, tuple)) and all(isinstance(c, Mapping) and set(c) == {"role", "shape"}
                                                  and isinstance(c["shape"], (list, tuple)) for c in cameras):
        return [{"role": c["role"], "shape": list(c["shape"])} for c in cameras]
    return cameras


def check_header(h: Any) -> dict[str, Any]:
    """The header, checked field by field. Anything missing, extra or out of range is refused, never defaulted."""
    if not isinstance(h, dict):
        raise ValueError("the artifact header is not a mapping")
    missing, extra = sorted(HEADER_KEYS - set(h)), sorted(set(h) - HEADER_KEYS)
    if missing or extra:
        raise ValueError(f"the artifact header has missing keys {missing} and unknown keys {extra}")
    if h["format"] != FORMAT or h["version"] != FORMAT_VERSION:
        raise ValueError(f"not a {FORMAT} v{FORMAT_VERSION} artifact: {h['format']!r} v{h['version']!r}")
    if h["kind"] not in MODEL_DEFAULTS:
        raise ValueError(f"unknown kind {h['kind']!r}")
    if not isinstance(h["arm"], str) or not h["arm"] or "/" in h["arm"]:
        raise ValueError(f"arm must be a bare role, got {h['arm']!r}")
    joints = h["joints"]
    if (not isinstance(joints, list) or not joints or len(set(joints)) != len(joints)
            or not all(isinstance(j, str) and j and "/" not in j for j in joints)):
        raise ValueError("joints must name each joint once, bare names")
    if not isinstance(h["units"], str) or not h["units"]:
        raise ValueError("units must be named")
    _check_cameras(h["cameras"])
    if h["kind"] == "smolvla" and not h["cameras"]:
        raise ValueError("smolvla reads at least one camera")
    if any(c["role"] == h["arm"] for c in h["cameras"]):
        raise ValueError("a camera role cannot be the arm's role")
    dt = h["dt"]
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not (math.isfinite(dt) and dt > 0):
        raise ValueError(f"dt must be a finite number > 0, got {dt!r}")
    if not isinstance(h["model"], dict) or check_model(h["kind"], h["model"]) != h["model"]:
        raise ValueError(f"model must state every {h['kind']} setting, each valid: "
                         f"{sorted(MODEL_DEFAULTS[h['kind']])}")
    seed = h["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 63:
        raise ValueError(f"seed must be a whole number >= 0, got {seed!r}")
    n = len(joints)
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
    w = h["weights"]
    if (not isinstance(w, dict) or set(w) != {"sha256", "bytes"} or not isinstance(w["sha256"], str)
            or len(w["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in w["sha256"])
            or isinstance(w["bytes"], bool) or not isinstance(w["bytes"], int) or w["bytes"] < 1):
        raise ValueError("weights must be {sha256: 64 hex, bytes: whole number >= 1}")
    if not isinstance(h["meta"], dict):
        raise ValueError("meta must be a mapping")
    return h


def pack(header: Mapping[str, Any], weights: bytes) -> bytes:
    """The artifact bytes: ``header`` (its ``weights`` entry filled in here) and the safetensors bytes."""
    h = {**dict(header), "weights": {"sha256": hashlib.sha256(weights).hexdigest(), "bytes": len(weights)}}
    check_header(h)
    head = canonical(h)
    return MAGIC + struct.pack("<Q", len(head)) + head + weights


def read_artifact(data: bytes) -> tuple[dict[str, Any], bytes]:
    """Header and weight bytes of artifact bytes. Refuses a wrong magic, a bad header, weights of another length or
    sha256 than the header states."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < 16 or data[:8] != MAGIC:
        raise ValueError(f"not a {FORMAT} artifact (bad magic)")
    (hlen,) = struct.unpack("<Q", data[8:16])
    if hlen > MAX_HEADER or 16 + hlen > len(data):
        raise ValueError("the artifact header length is out of range")
    try:
        h = json.loads(bytes(data[16:16 + hlen]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"the artifact header is not JSON: {e}") from None
    check_header(h)
    weights = bytes(data[16 + hlen:])
    if len(weights) != h["weights"]["bytes"]:
        raise ValueError(f"the artifact holds {len(weights)} weight bytes, its header says {h['weights']['bytes']}")
    if hashlib.sha256(weights).hexdigest() != h["weights"]["sha256"]:
        raise ValueError("the artifact's weights do not have the sha256 its header states")
    return h, weights


# ---------------------------------------------------------------- building LeRobot's model


def lerobot_version() -> str:
    from importlib import metadata

    return metadata.version("lerobot")


def _features(kind: str, n: int, cameras: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    from lerobot.configs.types import FeatureType, PolicyFeature

    inp: dict[str, Any] = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(n,))}
    for c in cameras:
        r, cl, ch = c["shape"]
        inp[f"observation.images.{c['role']}"] = PolicyFeature(type=FeatureType.VISUAL, shape=(ch, r, cl))
    if not cameras and kind in ("act", "diffusion"):
        inp["observation.environment_state"] = PolicyFeature(type=FeatureType.ENV, shape=(n,))
    out = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(n,))}
    return inp, out


def build_model(header: Mapping[str, Any], *, pretrained_backbone: bool = False) -> Any:
    """LeRobot's policy module for ``header``, freshly initialized on the CPU from ``header['seed']``. Only
    SmolVLA's ``load(None)`` asks for ``pretrained_backbone`` (its VLM from the local cache); nothing else loads any
    weight here."""
    import torch

    kind, m = header["kind"], dict(header["model"])
    inp, out = _features(kind, len(header["joints"]), header["cameras"])
    common = {"input_features": inp, "output_features": out, "device": "cpu", "use_amp": False}
    try:
        if kind == "act":
            from lerobot.policies.act.configuration_act import ACTConfig
            from lerobot.policies.act.modeling_act import ACTPolicy

            cfg = ACTConfig(**common, n_obs_steps=1, n_action_steps=m["chunk_size"], pretrained_backbone_weights=None,
                            temporal_ensemble_coeff=None, **m)
            make = ACTPolicy
        elif kind == "diffusion":
            from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
            from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

            # targets are offsets over action_std, not min-max scaled to [-1, 1]: no clamp at 1 while sampling;
            # padded steps (past an episode's end) stay out of the loss
            cfg = DiffusionConfig(**common, pretrained_backbone_weights=None, noise_scheduler_type="DDIM",
                                  crop_shape=None, clip_sample=False, do_mask_loss_for_padding=True,
                                  **{k: (tuple(v) if k == "down_dims" else v) for k, v in m.items()})
            make = DiffusionPolicy
        else:
            from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

            cfg = SmolVLAConfig(**common, load_vlm_weights=pretrained_backbone, **m)
            make = SmolVLAPolicy
    except (TypeError, ValueError) as e:
        raise ValueError(f"LeRobot refuses the {kind} settings: {e}") from None
    with _fork_rng(int(header["seed"])):
        policy = make(cfg)
    policy.to(torch.device("cpu"))
    policy.eval()
    return policy


@contextlib.contextmanager
def _fork_rng(seed: int):
    """Seeds torch's generator for the block and puts the caller's state back after it."""
    import torch

    state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    try:
        yield
    finally:
        torch.random.set_rng_state(state)


def weights_bytes(model: Any) -> bytes:
    """The model's state as safetensors bytes (tied tensors written once per name)."""
    from safetensors.torch import save

    return save({k: v.detach().to("cpu").contiguous().clone() for k, v in model.state_dict().items()})


def weight_problems(model: Any, weights: bytes) -> tuple[list[str], dict[str, Any]]:
    """Why ``weights`` cannot be ``model``'s state, each named (empty: they can), and the tensors. Every tensor the
    model has must be in the file with its shape and dtype, the file must hold nothing else, and every float must be
    finite: a missing tensor would otherwise keep its random init (a silent fallback init)."""
    import torch
    from safetensors.torch import load

    try:
        tensors = load(weights)
    except Exception as e:  # noqa: BLE001 - any parse failure is a refusal, named
        return [f"the weights are not a safetensors file: {type(e).__name__}: {e}"], {}
    want = model.state_dict()
    problems = []
    missing = sorted(set(want) - set(tensors))
    unknown = sorted(set(tensors) - set(want))
    if missing:
        problems.append(f"{len(missing)} model tensor(s) missing from the weights, so they would keep their random "
                        f"init (silent fallback init): {missing[:5]}")
    if unknown:
        problems.append(f"{len(unknown)} tensor(s) in the weights the model does not have: {unknown[:5]}")
    for k in sorted(set(want) & set(tensors)):
        a, b = want[k], tensors[k]
        if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
            problems.append(f"tensor {k} is {tuple(b.shape)} {b.dtype}, the model's is {tuple(a.shape)} {a.dtype}")
        elif b.is_floating_point() and not bool(torch.isfinite(b).all()):
            problems.append(f"tensor {k} holds NaN or infinity")
    return problems, tensors


def preflight(data: bytes) -> list[str]:
    """Smoke-load artifact bytes the way ``load`` does, without keeping anything: the header, LeRobot's model built
    from it, and every weight checked against the model (no silent fallback init). Returns the problems, each named;
    an empty list means the artifact loads with every tensor from its file. SmolVLA's tokenizer must load too. Never
    raises for a bad artifact: a step that cannot run is a problem, named."""
    try:
        header, weights = read_artifact(data)
    except ValueError as e:
        return [str(e)]
    try:
        model = build_model(header)
    except Exception as e:  # noqa: BLE001 - a model that cannot be built is a refusal, named
        return [f"the {header['kind']} model cannot be built: {type(e).__name__}: {e}"]
    problems, _ = weight_problems(model, weights)
    if header["kind"] == "smolvla":
        tok = getattr(getattr(getattr(getattr(model, "model", None), "vlm_with_expert", None), "processor", None),
                      "tokenizer", None)
        if tok is None:
            problems.append("SmolVLA's tokenizer did not load")
    return problems


# ---------------------------------------------------------------- the adapters


class LeRobotPolicy(Policy):
    """A LeRobot policy running on the CPU in this process. Subclasses name the kind."""

    KIND: ClassVar[str] = ""
    REQUIRES = ("pkg:lerobot", "pkg:torch")

    def __init__(self, arm: str = "follower", joints: Sequence[str] = SO101_JOINTS,
                 cameras: Sequence[Mapping[str, Any]] = (), dt: float = 1 / 30, units: str = "rad", seed: int = 0,
                 model: Mapping[str, Any] | None = None):
        n = len(joints)
        header = {"format": FORMAT, "version": FORMAT_VERSION, "kind": self.KIND, "arm": arm, "joints": list(joints),
                  "units": units, "cameras": _camera_list(cameras),
                  "dt": dt, "model": check_model(self.KIND, model), "seed": seed,
                  "norm": {"stats_id": None, "stats_digest": None, "state_mean": [0.0] * n, "state_std": [1.0] * n,
                           "action_std": [1.0] * n, "action_min": [-OPEN_RANGE] * n,
                           "action_max": [OPEN_RANGE] * n},
                  "weights": {"sha256": "0" * 64, "bytes": 1}, "meta": {"untrained_seed": seed}}
        check_header(header)
        self._defaults = header
        self._set_header(header)
        self.model: Any = None
        #: sha256 of the artifact bytes loaded, None for the untrained default or before any load
        self.artifact_sha256: str | None = None
        self._tokenizer: Any = None

    # -- header and specs

    def _set_header(self, h: dict[str, Any]) -> None:
        self.header = h
        self.kind = h["kind"]
        self.arm, self.joints, self.units = h["arm"], tuple(h["joints"]), h["units"]
        self.cameras = tuple((c["role"], tuple(c["shape"])) for c in h["cameras"])
        self.dt = float(h["dt"])
        self.horizon = rows_per_call(self.kind, h["model"])
        self.n_obs_steps = obs_steps(self.kind, h["model"])
        norm = h["norm"]
        self._mu, self._sd, self._asd = norm["state_mean"], norm["state_std"], norm["action_std"]
        self._amin, self._amax = norm["action_min"], norm["action_max"]
        self._names: tuple[str, ...] | None = None

    @property
    def state_key(self) -> str:
        return f"{self.arm}/joint_states"

    @property
    def norm_stats_id(self) -> str | None:
        return self.header["norm"]["stats_id"]

    def observation_spec(self):
        from rplat.schema import ObservationPart

        h = self.n_obs_steps
        parts = [ObservationPart(key=self.state_key, kind="joint_state", role=self.arm, shape=(len(self.joints),),
                                 history=h)]
        for role, shape in self.cameras:
            parts.append(ObservationPart(key=role, kind="image", role=role, shape=shape, history=h))
        if "language" in self.CAPABILITIES:
            parts.append(ObservationPart(key="instruction", kind="language"))
        return tuple(parts)

    def action_spec(self):
        from rplat.schema import ActionPart, ActionSpec

        return ActionSpec(parts=[ActionPart(arm=self.arm, space="joint_position", reference="absolute",
                                            units=self.units, components=self.joints)])

    def identity_settings(self) -> dict[str, Any]:
        """What decides its chunks besides its specs (a policy server's identity hashes it)."""
        return {k: v for k, v in self.header.items() if k != "weights"}

    # -- load and save

    def load(self, artifact_path: str | None) -> None:
        if artifact_path is None:
            header = dict(self._defaults)
            model = build_model(header, pretrained_backbone=self.KIND == "smolvla")
            self.install(header, model, None)
            return
        with open(artifact_path, "rb") as f:
            data = f.read()
        self.load_bytes(data)

    def load_bytes(self, data: bytes) -> None:
        """Load an artifact from its bytes (read once, hashed as read). Refused, with every problem named, unless
        every tensor of the model comes from the file."""
        header, weights = read_artifact(data)
        if header["kind"] != self.KIND:
            raise ValueError(f"the artifact is a {header['kind']} policy, this adapter runs {self.KIND}")
        model = build_model(header)
        problems, tensors = weight_problems(model, weights)
        if problems:
            raise ValueError("the artifact does not load: " + "; ".join(problems))
        result = model.load_state_dict(tensors, strict=True)
        if result.missing_keys or result.unexpected_keys:  # strict raises first; checked again, fail closed
            raise ValueError(f"the artifact does not load: missing {result.missing_keys}, "
                             f"unexpected {result.unexpected_keys}")
        model.eval()
        self.install(header, model, hashlib.sha256(data).hexdigest())

    def install(self, header: dict[str, Any], model: Any, sha: str | None) -> None:
        self._set_header(header)
        self.model = model
        self.artifact_sha256 = sha
        self._tokenizer = None
        self.reset()

    def to_bytes(self) -> bytes:
        if self.model is None:
            raise RuntimeError("no model is loaded: call load first")
        return pack({k: v for k, v in self.header.items() if k != "weights"}, weights_bytes(self.model))

    def save(self, path: str) -> None:
        """Write the artifact whole or not at all: a temporary file next to ``path``, then an atomic rename."""
        import os
        import tempfile

        data = self.to_bytes()
        d = os.path.dirname(os.path.abspath(path))
        fd, tmp = tempfile.mkstemp(prefix=".lerobot-", dir=d)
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

    # -- running

    def reset(self) -> None:
        """Clears LeRobot's own queues: nothing carries over to the next episode."""
        if self.model is not None:
            self.model.reset()

    def batch(self, inp: PolicyInput) -> tuple[dict[str, Any], Any]:
        """LeRobot's input batch for one call (batch size 1) and the newest measured state (float64)."""
        import numpy as np
        import torch

        s = np.asarray(inp.observations[self.state_key], dtype=np.float64)
        now = s[-1] if self.n_obs_steps > 1 else s
        x = torch.from_numpy(((s - np.asarray(self._mu)) / np.asarray(self._sd)).astype(np.float32))[None]
        out: dict[str, Any] = {"observation.state": x}
        if not self.cameras and self.kind in ("act", "diffusion"):
            out["observation.environment_state"] = x
        for role, _ in self.cameras:
            img = np.asarray(inp.observations[role])
            if img.dtype != np.uint8:
                raise ValueError(f"camera {role!r} must be uint8, got {img.dtype}")
            t = torch.from_numpy(np.ascontiguousarray(img)).to(torch.float32) / 255.0
            out[f"observation.images.{role}"] = t.movedim(-1, -3)[None]  # (..., H, W, 3) -> (1, ..., 3, H, W)
        if self.kind == "smolvla":
            out.update(self._tokens(inp.instruction))
        return out, now

    def _tokens(self, instruction: str) -> dict[str, Any]:
        if self._tokenizer is None:
            self._tokenizer = self.model.model.vlm_with_expert.processor.tokenizer
        text = instruction if instruction.endswith("\n") else instruction + "\n"
        t = self._tokenizer([text], padding="max_length", padding_side="right", truncation=True,
                            max_length=int(self.header["model"]["tokenizer_max_length"]), return_tensors="pt")
        return {"observation.language.tokens": t["input_ids"],
                "observation.language.attention_mask": t["attention_mask"].bool()}

    def _noise(self) -> Any:
        """The starting sample of a sampling policy, drawn from the artifact's seed: the same input, the same chunk."""
        import torch

        m = self.header["model"]
        g = torch.Generator().manual_seed(int(self.header["seed"]))
        if self.kind == "diffusion":
            return torch.randn((1, m["horizon"], len(self.joints)), generator=g)
        return torch.randn((1, m["chunk_size"], self.model.config.max_action_dim), generator=g)

    def predict(self, batch: Mapping[str, Any]) -> Any:
        """LeRobot's normalized chunk for ``batch``, (1, rows, joints)."""
        import torch

        with torch.no_grad():
            if self.kind == "act":
                return self.model.predict_action_chunk(dict(batch))
            out = self.model.predict_action_chunk(dict(batch), noise=self._noise())
            return out[:, :self.horizon]

    def infer(self, inp: PolicyInput):
        import numpy as np

        from rplat.schema import ActionChunk

        if self.model is None:
            raise RuntimeError("no model is loaded: call load first")
        check_input(self.observation_spec(), inp)
        batch, now = self.batch(inp)
        y = self.predict(batch)[0].float().cpu().numpy().astype(np.float64)
        if y.shape != (self.horizon, len(self.joints)):
            raise ValueError(f"the network gave a chunk of shape {y.shape}, expected {(self.horizon, len(self.joints))}")
        rows = now[None, :] + y * np.asarray(self._asd)[None, :]
        if not np.all(np.isfinite(rows)):
            raise ValueError("the network gave NaN or infinity")
        rows = np.clip(rows, self._amin, self._amax)  # never past what the expert commanded in training
        if self._names is None:
            self._names = tuple(self.action_spec().names)
        return ActionChunk(names=self._names, horizon=self.horizon, dt=self.dt, data=tuple(rows.ravel().tolist()))

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir):
        yield cls()


@register("policy", "lerobot_act")
class LeRobotAct(LeRobotPolicy):
    """LeRobot ACT (Action Chunking Transformer) on the CPU: joints (and cameras) in, a chunk of joint positions out."""

    KIND = "act"
    CAPABILITIES = frozenset({"chunks", "save"})
    BLOCKS = "the LeRobot ACT policy"


@register("policy", "lerobot_diffusion")
class LeRobotDiffusion(LeRobotPolicy):
    """LeRobot Diffusion Policy (DDIM, seeded) on the CPU: the last joint samples in, a chunk of joint positions out."""

    KIND = "diffusion"
    CAPABILITIES = frozenset({"chunks", "save", "history"})
    BLOCKS = "the LeRobot Diffusion policy"


@register("policy", "lerobot_smolvla")
class LeRobotSmolVla(LeRobotPolicy):
    """LeRobot SmolVLA on the CPU: joints, cameras and the instruction in, a chunk of joint positions out."""

    KIND = "smolvla"
    CAPABILITIES = frozenset({"chunks", "save", "language"})
    REQUIRES = ("pkg:lerobot", "pkg:torch", "pkg:transformers", "pkg:num2words")
    BLOCKS = "the LeRobot SmolVLA policy (vision, language, action)"
    CONFORMANCE_CAMERAS = ({"role": "cam_front", "shape": [48, 64, 3]},)

    def __init__(self, arm: str = "follower", joints: Sequence[str] = SO101_JOINTS,
                 cameras: Sequence[Mapping[str, Any]] = CONFORMANCE_CAMERAS, **kw: Any):
        super().__init__(arm=arm, joints=joints, cameras=cameras, **kw)

    @classmethod
    def available(cls) -> tuple[bool, str]:
        ok, why = super().available()
        if not ok:
            return ok, why
        why = backbone_missing(SMOLVLA_BACKBONE)
        return (not why, why)


def backbone_missing(repo_id: str) -> str:
    """Why the VLM backbone ``repo_id`` cannot be read from the local Hugging Face cache, or "" when it can. Looks
    at the cache only, never the network."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return "missing package huggingface_hub"
    absent = []
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        try:
            found = try_to_load_from_cache(repo_id, name)
        except Exception:  # noqa: BLE001 - an unreadable cache is an unmet need, named
            found = None
        if not isinstance(found, str):
            absent.append(name)
    if absent:
        return (f"needs the SmolVLA backbone {repo_id} in the local Hugging Face cache (missing {absent}; "
                f"huggingface-cli download {repo_id}, about 1 GB)")
    return ""
