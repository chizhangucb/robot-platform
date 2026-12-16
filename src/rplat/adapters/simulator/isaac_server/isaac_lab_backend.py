"""The real backend: the sim6 cell in Isaac Lab, on an NVIDIA RTX GPU.

Requirements, checked before anything starts (``requirement_problems``), each refused by name:

- an NVIDIA GPU with RT cores and at least 16 GiB of memory. NVIDIA's Isaac Sim requirements page (read 2026-12-16,
  Isaac Sim 6.0): minimum GeForce RTX 4080 16 GB, and "GPUs without RT Cores (A100, H100) are not supported". The
  GPU is read from ``nvidia-smi``; a name this module does not know to have RT cores is refused, never guessed.
- the ``isaaclab`` package (Isaac Lab 3.0, with Isaac Sim). It cannot live in rplat's own environment: Isaac Lab
  3.0 pins MuJoCo below 3.13 (through ``newton``), rplat needs 4.1 or later. So the server runs in Isaac Lab's own
  Python (``isaac_server/__init__.py`` says how).

The cell. Built from the same pinned MJCF (``rplat/assets/sim6_cell.xml``) the MuJoCo station and the twin's scene
read, converted to USD by Isaac Lab's MJCF importer, with the sim6 judge rule (``ball_in_tray``, ``SETTLE_S``,
``REST_SPEED``) applied to Isaac's own ball and tray positions. This server builds only the cell the pinned file
describes: a hello whose asset hash differs from this machine's copy is refused.

Not yet run. This module is written from the Isaac Lab 3.0 API reference and has never executed: no machine in the
build has an RTX GPU. The first paid run (``docs/build-plan.md`` C14, after Chi's yes) is its first execution. CI
covers everything around it with the fake server (``fake_isaac``), the same wire and the same server loop.
"""
from __future__ import annotations

import math
import re
import shutil
import subprocess
from typing import Any

from rplat.adapters.simulator.isaac_server.server import Backend

#: GPU name patterns known to have RT cores (GeForce RTX, RTX PRO, RTX Ada and Ampere workstation cards, and the data
#: centre parts built on the same chips). Anything else (A100, H100, H200, B200, V100, an unknown name) is refused.
RT_CORE_GPUS = (r"\bRTX\b", r"\bL4\b", r"\bL20\b", r"\bL40S?\b", r"\bA10G?\b", r"\bA40\b", r"\bA16\b", r"\bA2\b")
MIN_GPU_MIB = 16 * 1024 - 512  # 16 GiB cards report a little less than 16384 MiB
ENGINE = "isaac_lab"


def gpu_problem(nvidia_smi_csv: str | None) -> str:
    """Why no GPU here can run Isaac Sim, from ``nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,
    nounits`` output (None: the tool is missing). "" when at least one GPU qualifies."""
    if nvidia_smi_csv is None:
        return "no NVIDIA driver here (nvidia-smi not found): Isaac Lab needs an NVIDIA RTX GPU"
    seen = []
    for line in (ln.strip() for ln in nvidia_smi_csv.splitlines() if ln.strip()):
        name, _, mem = line.rpartition(",")
        name = name.strip()
        try:
            mib = float(mem)
        except ValueError:
            seen.append(f"{line!r} (unreadable)")
            continue
        if not math.isfinite(mib):
            seen.append(f"{line!r} (unreadable)")
            continue
        rt = any(re.search(p, name, re.IGNORECASE) for p in RT_CORE_GPUS)
        if rt and mib >= MIN_GPU_MIB:
            return ""
        seen.append(f"{name} {mib:.0f} MiB ({'under 16 GiB' if rt else 'no RT cores known for this GPU'})")
    if not seen:
        return "nvidia-smi lists no GPU: Isaac Lab needs an NVIDIA RTX GPU"
    return ("no GPU here can run Isaac Sim (it needs RT cores and 16 GiB; A100 and H100 have no RT cores): "
            + "; ".join(seen))


def read_gpus() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError) as e:
        return f"nvidia-smi failed: {e}, nan"
    return out.stdout


def requirement_problems(gpus: str | None = ..., has_isaaclab: bool | None = None) -> list[str]:  # type: ignore[assignment]
    """Every unmet requirement of the real backend, by name. Empty when it can start."""
    import importlib.util

    out = []
    why = gpu_problem(read_gpus() if gpus is ... else gpus)
    if why:
        out.append(why)
    if has_isaaclab is None:
        try:
            has_isaaclab = importlib.util.find_spec("isaaclab") is not None
        except (ImportError, ValueError):
            has_isaaclab = False
    if not has_isaaclab:
        out.append("missing package isaaclab (run the server with Isaac Lab's Python: ./isaaclab.sh -p -m "
                   "rplat.adapters.simulator.isaac_server)")
    return out


class IsaacLabBackend(Backend):
    """The sim6 cell in Isaac Lab, headless. One environment, sim time advanced only by ``step``."""

    ENGINE = ENGINE

    def __init__(self) -> None:
        problems = requirement_problems()
        if problems:
            raise RuntimeError("the Isaac Lab backend cannot start: " + "; ".join(problems))
        from isaaclab.app import AppLauncher

        self._app = AppLauncher(headless=True).app  # Isaac Sim starts here, before any other isaaclab import
        self._sim = None
        self._held = None
        self._fault = None
        self._settled = 0.0

    def build(self, hello: dict[str, Any]) -> dict[str, Any]:
        import hashlib
        import tempfile

        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
        from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg

        from rplat import assets
        from rplat.adapters.robot.sim6 import ASSET

        want = hello["asset"]
        if want["file"] != ASSET:
            raise ValueError(f"this server builds {ASSET}, not {want['file']}")
        path = assets.asset_path(ASSET)  # checked against this machine's pin
        have = hashlib.sha256(path.read_bytes()).hexdigest()
        if have != want["sha256"]:
            raise ValueError(f"{ASSET} here is {have[:12]}, the station's is {want['sha256'][:12]}: same rplat "
                             "version on both ends")
        if self._sim is not None:
            self._sim.clear_instance()
        hz = float(hello["control_hz"])
        self._dt = 1.0 / hz
        self._sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=self._dt / 4, device="cuda:0"))
        usd_dir = tempfile.mkdtemp(prefix="rplat-isaac-")
        usd = MjcfConverter(MjcfConverterCfg(asset_path=str(path), usd_dir=usd_dir, fix_base=True,
                                             import_physics_scene=True)).usd_path
        # the importer makes the arm an articulation (base fixed) and the ball a free rigid body; table and tray are
        # static, so the tray stays where the MJCF puts it (a reset that moves it is refused)
        self._cell = Articulation(ArticulationCfg(prim_path="/World/cell", spawn=sim_utils.UsdFileCfg(usd_path=usd)))
        self._ball = RigidObject(RigidObjectCfg(prim_path="/World/cell/ball", spawn=None))
        self._sim.reset()
        names = list(self._cell.joint_names)
        self._jid = [names.index(j) for j in hello["joints"]]  # ValueError names a joint the cell lacks
        limits = self._cell.data.joint_pos_limits[0].cpu().tolist()
        self._tray = None  # set by the first reset
        self._torch = torch
        self._held, self._fault, self._settled = None, None, 0.0
        gpu = (read_gpus() or "").splitlines()
        return {"engine_version": _version(), "gpu": gpu[0].strip() if gpu else "",
                "asset_sha256": have, "scene_digest": hello["scene_digest"], "joints": list(hello["joints"]),
                "lo": [limits[i][0] for i in self._jid], "hi": [limits[i][1] for i in self._jid]}

    def reset(self, arm: list[float], ball: list[float], tray: list[float]) -> None:
        t, c = self._torch, self._cell
        if self._tray is None:
            self._tray = list(tray)  # the first reset states where the pinned cell has its tray
        elif any(abs(a - b) > 1e-9 for a, b in zip(tray, self._tray)):
            raise ValueError(f"the tray is static in the imported cell: it stays at {self._tray}, {tray} was asked")
        q = c.data.default_joint_pos.clone()
        q[0, self._jid] = t.tensor(arm, device=q.device, dtype=q.dtype)
        c.write_joint_state_to_sim(q, t.zeros_like(q))
        c.set_joint_position_target(q)
        c.write_data_to_sim()
        b = self._ball
        b.write_root_pose_to_sim(t.tensor([ball], device=q.device, dtype=q.dtype))
        b.write_root_velocity_to_sim(t.zeros((1, 6), device=q.device, dtype=q.dtype))
        self._sim.step(render=False)
        c.update(self._sim.get_physics_dt())
        b.update(self._sim.get_physics_dt())
        self._held, self._fault, self._settled = None, None, 0.0

    def step(self, target: list[float]) -> None:
        from rplat.adapters.robot.sim6 import REST_SPEED, ball_in_tray

        t, c = self._torch, self._cell
        q = c.data.joint_pos_target.clone()
        q[0, self._jid] = t.tensor(target, device=q.device)
        c.set_joint_position_target(q)
        n = max(1, round(self._dt / self._sim.get_physics_dt()))
        for _ in range(n):
            c.write_data_to_sim()
            self._sim.step(render=False)
            c.update(self._sim.get_physics_dt())
            self._ball.update(self._sim.get_physics_dt())
        s = self.state()
        if not all(math.isfinite(x) for x in (*s["joints"], *s["ball"])):
            self._fault = "non-finite position"
            return
        inside = ball_in_tray(s["ball"][:3], s["tray"]) and s["ball_speed"] < REST_SPEED
        self._settled = self._settled + self._dt if inside else 0.0

    def state(self) -> dict[str, Any]:
        b = self._ball.data
        joints = self._cell.data.joint_pos[0].cpu().tolist()
        return {"sim_time": float(self._sim.current_time), "joints": [joints[i] for i in self._jid],
                "ball": [*b.root_pos_w[0].cpu().tolist(), *b.root_quat_w[0].cpu().tolist()],
                "ball_speed": float(b.root_lin_vel_w[0].norm()), "tray": list(self._tray or (0.0, 0.0, 0.0)),
                "settled_s": self._settled, "fault": self._fault}

    def hold(self, reason: str) -> None:
        self._held = reason  # no more steps: the position targets stay, the paused sim holds the arm

    def close(self) -> None:
        self._app.close()


def _version() -> str:
    from importlib import metadata

    try:
        return metadata.version("isaaclab")
    except metadata.PackageNotFoundError:
        return "unknown"
