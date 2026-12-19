"""A Ctrl-C injected at a chosen line (tests/sim, tests/station: the sim camera worker's open and close)."""
import dis

_NOP = dis.opmap["NOP"]


def interrupt_at_line(k: int, files: set[str]):
    """A trace function (for ``sys.settrace``) that raises ``KeyboardInterrupt`` at the ``k``-th line run on this
    thread in ``files``, as a Ctrl-C landing there would; and a counter of the lines seen. A line counts at its first
    run in a frame only: a ``with`` line runs again as its block exits, past where an exception still exits the block
    (a signal's handler never runs there, so an interrupt there is not a Ctrl-C's). A line that starts with a no-op
    (a ``try:``) is skipped for the same reason: no handler runs at a no-op, and an exception raised there by a
    trace function can fall outside the enclosing ``with``'s cleanup, which no Ctrl-C can do."""
    seen = [0]
    lines: set[tuple[int, int]] = set()

    def local(frame, event, arg):
        if event == "line" and (id(frame), frame.f_lineno) not in lines \
                and frame.f_code.co_code[frame.f_lasti] != _NOP:
            lines.add((id(frame), frame.f_lineno))
            seen[0] += 1
            if seen[0] == k:
                raise KeyboardInterrupt(f"injected at line {k} ({frame.f_code.co_name}:{frame.f_lineno})")
        return local

    def call(frame, event, arg):
        return local if frame.f_code.co_filename in files else None

    return call, seen
