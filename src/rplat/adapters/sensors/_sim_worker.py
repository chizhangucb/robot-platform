"""The sim camera worker process: draws and JPEG encodes a sim6 cell's cameras off the control loop's thread.

Run by ``SimSensors`` (``worker=True``) as ``python -m rplat.adapters.sensors._sim_worker <in fd> <out fd> <parent
pid>``, in a process group of its own in its parent's session, with every stop and terminal signal ignored, so a
Ctrl-C at the terminal or a closed terminal never ends it: its parent ends it, and it ends itself within
``PARENT_CHECK_S`` of its parent's death, even in the middle of a drawing, and even if it was stopped then (its
orphaned group gets SIGCONT from the kernel; on Linux the kernel kills it, ``PR_SET_PDEATHSIG``). Its two pipes carry
pickled messages (``multiprocessing.connection``):

- in: ``("init", cell class, its model, renderer name, (rows, cols), [sim camera per role], jpeg quality)`` once,
  then ``("frame", n, scene state)`` one at a time (the parent sends the next only after this one's answer), then
  ``("stop",)``. End of input (the parent closed its end or died) ends it too.
- out: ``("ready",)`` once the cell and the renderer are built, then for each frame ``("frame", n, images, jpegs,
  seconds)``, the images in the order of the roles. Any failure is ``("error", why)``, then it exits.

A process, not a thread: drawing and encoding holds the interpreter lock most of the time (two drawing threads
draw only 1.15 times what one does), so on a thread it would slow the loop it is meant to keep clear.
"""
from __future__ import annotations

import io
import signal
import sys
import time
from typing import Any


def _quiet_signals() -> None:
    """The parent decides when this process ends: stop signals sent to a whole process group are not ours, and the
    terminal's job control never stops us (a write to the terminal from a background group would, under ``stty
    tostop``)."""
    for name in ("SIGINT", "SIGHUP", "SIGQUIT", "SIGTSTP", "SIGTTIN", "SIGTTOU"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)
    signal.pthread_sigmask(signal.SIG_SETMASK, [])  # a parent's blocked stop signals do not carry over


#: how often the worker checks that its parent is still there (a drawing that never returns cannot read the
#: end of its pipe, so the pipe alone is not enough)
PARENT_CHECK_S = 0.5


def _die_with_parent() -> None:
    """On Linux, have the kernel kill this process when the thread that started it ends (it ends the worker when it
    ends, so the two coincide), even a stopped one. Elsewhere, and if it fails, the watch below does it."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        ctypes.CDLL(None, use_errno=True).prctl(1, int(signal.SIGKILL), 0, 0, 0)  # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001 (the parent watch still ends it)
        pass


def _watch_parent(parent: int) -> None:
    """End this process the moment its parent is gone, whatever its main thread is doing."""
    import os
    import threading

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(PARENT_CHECK_S)
        os._exit(0)

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()


def _jpeg(img: Any, quality: int) -> bytes:
    import numpy as np
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def serve(rx: Any, tx: Any) -> int:
    from rplat import slots

    try:
        msg = rx.recv()
        if not (isinstance(msg, tuple) and len(msg) == 7 and msg[0] == "init"):
            raise ValueError(f"the first message is init, got {str(msg)[:80]}")
        _, cls, model, renderer, size, sources, quality = msg
        cell = cls.drawing(model)
        draw = slots.create("renderer", renderer)
        rows, cols = size
        tx.send(("ready",))  # a renderer that cannot draw this cell fails on the first frame, which open waits for
    except EOFError:
        return 0
    except Exception as e:  # noqa: BLE001 (said to the parent, which refuses to open)
        tx.send(("error", f"{type(e).__name__}: {e}"))
        return 1
    while True:
        try:
            msg = rx.recv()
        except EOFError:
            return 0
        if msg == ("stop",):
            return 0
        try:
            _, n, state = msg
            t = time.perf_counter()
            cell.show(state)
            images = [draw.render(cell, src, cols, rows) for src in sources]
            jpegs = [_jpeg(img, quality) for img in images]
            tx.send(("frame", n, images, jpegs, time.perf_counter() - t))
        except (BrokenPipeError, EOFError):
            return 0
        except Exception as e:  # noqa: BLE001 (said to the parent, which fails its next read)
            try:
                tx.send(("error", f"{type(e).__name__}: {e}"))
            except OSError:
                pass
            return 1


def main(argv: list[str]) -> int:
    from multiprocessing.connection import Connection

    import os

    _quiet_signals()
    _die_with_parent()
    _watch_parent(int(argv[2]) if len(argv) > 2 else os.getppid())
    rx, tx = Connection(int(argv[0]), writable=False), Connection(int(argv[1]), readable=False)
    try:
        return serve(rx, tx)
    finally:
        rx.close()
        tx.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
