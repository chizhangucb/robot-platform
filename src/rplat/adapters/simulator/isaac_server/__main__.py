"""``python -m rplat.adapters.simulator.isaac_server --listen tcp://127.0.0.1:8900``: serve the sim6 cell in Isaac Lab.

Checks the requirements first and exits 2 naming every unmet one (no RTX GPU, no Isaac Lab), before Isaac Sim
starts. Runs until Ctrl-C or SIGTERM.

``--fake`` first serves the fake instead (MuJoCo behind the same wire, ``rplat.adapters.simulator.fake_isaac``): no
GPU, for CI and this Mac. It also takes ``--step-delay-ms`` and ``--drop-at-tick``.
"""
from __future__ import annotations

import argparse
import signal
import sys
import threading


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["--fake"]:
        from rplat.adapters.simulator.fake_isaac import main as fake_main

        return fake_main(argv[1:])
    import os

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # cuda:0 is then nvidia-smi's GPU, the one checked
    from rplat.adapters.simulator.isaac_server.isaac_lab_backend import IsaacLabBackend, requirement_problems
    from rplat.adapters.simulator.isaac_server.server import IsaacServer

    ap = argparse.ArgumentParser(prog="python -m rplat.adapters.simulator.isaac_server",
                                 epilog="--fake (first) serves the MuJoCo fake instead; see its own --help")
    ap.add_argument("--listen", default="tcp://127.0.0.1:8900", help="tcp://127.0.0.1:PORT or unix:///path")
    args = ap.parse_args(argv)
    problems = requirement_problems()
    if problems:
        for p in problems:
            print(f"isaac-server: cannot start: {p}", file=sys.stderr)
        return 2
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    with IsaacServer(IsaacLabBackend(), args.listen) as srv:
        print(f"isaac-server: serving the sim6 cell on {srv.address}", file=sys.stderr, flush=True)
        try:
            stop.wait()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
