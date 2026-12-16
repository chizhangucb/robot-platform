"""CHI-1093 probe (temporary): sample CPU accounting every 10 ms while a loop perf test runs (Linux /proc only).

Writes JSON lines: wall ns, /proc/stat cpu totals, per-thread jiffies of the test process, and every 5th sample the
jiffies of every other process."""
import json
import os
import sys
import time


def _stat_cpu():
    with open("/proc/stat") as f:
        return [int(x) for x in f.readline().split()[1:9]]  # user nice system idle iowait irq softirq steal


def _jiffies(path):
    try:
        with open(path) as f:
            s = f.read()
    except OSError:
        return None, None
    comm = s[s.index("(") + 1:s.rindex(")")]
    rest = s[s.rindex(")") + 2:].split()
    return comm, int(rest[11]) + int(rest[12])


def main(pid, out):
    n = 0
    with open(out, "w") as f:
        while True:
            rec = {"t": time.time_ns(), "cpu": _stat_cpu(), "threads": {}}
            try:
                for tid in os.listdir(f"/proc/{pid}/task"):
                    comm, j = _jiffies(f"/proc/{pid}/task/{tid}/stat")
                    if comm is not None:
                        rec["threads"][f"{tid}:{comm}"] = j
            except FileNotFoundError:
                return
            if n % 5 == 0:
                others = {}
                me = os.getpid()
                for p in os.listdir("/proc"):
                    if p.isdigit() and int(p) not in (pid, me):
                        comm, j = _jiffies(f"/proc/{p}/stat")
                        if comm is not None and j:
                            others[f"{p}:{comm}"] = j
                rec["others"] = others
            f.write(json.dumps(rec) + "\n")
            n += 1
            time.sleep(0.01)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
