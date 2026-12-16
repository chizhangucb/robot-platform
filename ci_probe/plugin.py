"""CHI-1093 probe (temporary): around every loop perf test, sample CPU accounting from a separate process and, at
the end, line the late ticks up against it. Also records what is alive in the test process as the test starts."""
import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

LOOP_PERF = ("test_station_jitter_perf.py", "test_takeover_perf.py", "test_collect_perf.py")
OUT = Path(os.environ.get("RPLAT_PROBE_DIR", "probe"))
_state = {}


def _is_loop_perf(item):
    return any(name in item.nodeid for name in LOOP_PERF)


def _children():
    try:
        return subprocess.run(["ps", "-o", "pid,etimes,pcpu,args", "--ppid", str(os.getpid())],
                              capture_output=True, text=True).stdout.strip()
    except OSError as e:
        return repr(e)


def pytest_runtest_setup(item):
    if not _is_loop_perf(item):
        return
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{len(list(OUT.glob('*.samples')))}"
    samples = OUT / f"{tag}.samples"
    _state["samples"] = samples
    _state["tag"] = tag
    _state["alive"] = {
        "test": item.nodeid, "load": os.getloadavg(), "threads": sorted(t.name for t in threading.enumerate()),
        "gc_objects": len(gc.get_objects()), "gc_frozen": gc.get_freeze_count(), "children": _children(),
        "fds": len(os.listdir(f"/proc/{os.getpid()}/fd")),
    }
    _state["proc"] = subprocess.Popen([sys.executable, str(Path(__file__).with_name("sampler.py")),
                                       str(os.getpid()), str(samples)])
    time.sleep(0.05)


def pytest_runtest_teardown(item):
    p = _state.pop("proc", None)
    if p is None:
        return
    p.terminate()
    p.wait()
    try:
        report = _analyse(item)
    except Exception as e:  # a probe must never fail the run
        report = {"error": repr(e)}
    report["alive"] = _state["alive"]
    with open(OUT / "report.jsonl", "a") as f:
        f.write(json.dumps(report) + "\n")


def _ticks(home):
    from rplat.data.session import SessionReader, control_topic

    out = []
    for path in sorted(home.rglob("*.mcap")):
        try:
            r = SessionReader(path)
        except Exception:
            continue
        segs = [e["data"] for e in r.events() if e["type"] == "control_loop"]
        if not segs:
            continue
        roles = sorted({s.role for s in r.streams() if s.kind == "control_step"})
        times = {m.data["step"]: m.log_time_ns for m in r.messages([control_topic(roles[0])])}
        for s in segs:
            for st in sorted(times):
                if s["first_step"] <= st < s["first_step"] + s["ticks"] + s["skipped"]:
                    due = s["t0_ns"] + (st - s["first_step"]) * s["period_ns"]
                    out.append((due, (times[st] - due) / 1e6))
    return out


def _analyse(item):
    tmp = item.funcargs.get("tmp_path")
    ticks = _ticks(Path(tmp)) if tmp else []
    rows = [json.loads(line) for line in open(_state["samples"])]
    late = [t for t in ticks if t[1] > 5.0]
    bins = []  # one per 100 ms around the test
    if rows:
        t0 = rows[0]["t"]
        by = {}
        for r in rows:
            by.setdefault((r["t"] - t0) // 100_000_000, []).append(r)
        last_others = None
        for b in sorted(by):
            a, z = by[b][0], by[b][-1]
            d = [z["cpu"][i] - a["cpu"][i] for i in range(8)]
            thr = {k: z["threads"].get(k, 0) - a["threads"].get(k, 0) for k in z["threads"]}
            oth = [r["others"] for r in by[b] if "others" in r]
            top = {}
            if oth and last_others is not None:
                top = {k: v - last_others.get(k, 0) for k, v in oth[-1].items() if v - last_others.get(k, 0) > 0}
            if oth:
                last_others = oth[-1]
            lo, hi = t0 + b * 100_000_000, t0 + (b + 1) * 100_000_000
            in_bin = [lt for due, lt in ticks if lo <= due < hi]
            bins.append({"bin": int(b), "ticks": len(in_bin), "max_late_ms": round(max(in_bin), 2) if in_bin else None,
                         "user": d[0], "sys": d[2], "idle": d[3], "iowait": d[4], "steal": d[7],
                         "threads": {k: v for k, v in thr.items() if v}, "others": dict(sorted(top.items(), key=lambda kv: -kv[1])[:4])})
    lat = sorted(t[1] for t in ticks)
    p99 = lat[int(len(lat) * 0.99)] if lat else None
    clean = [b for b in bins if b["ticks"] and b["max_late_ms"] is not None and b["max_late_ms"] < 2]
    hot = [b for b in bins if b["max_late_ms"] is not None and b["max_late_ms"] > 5]
    def _mean(key, bs):
        return round(sum(b[key] for b in bs) / len(bs), 2) if bs else None
    return {"test": item.nodeid, "ticks": len(ticks), "late_over_5ms": len(late), "p99_ms": p99,
            "clean_bins": len(clean), "hot_bins": len(hot),
            "steal_per_bin_clean": _mean("steal", clean), "steal_per_bin_hot": _mean("steal", hot),
            "idle_per_bin_clean": _mean("idle", clean), "idle_per_bin_hot": _mean("idle", hot),
            "hot": hot, "sample_clean": clean[:3]}
