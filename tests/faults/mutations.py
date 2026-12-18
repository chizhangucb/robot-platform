"""The mutation pass of the v2 fault table (plan C13): each row's check, removed, fails that row's tests.

``fault_table.py`` names, for every seeded fault, the check meant to catch it. A test that still passes with that
check gone proves nothing about it: another check caught the fault, or none did. Here every row has a mutation, the
smallest edit that removes its check (and its ``also`` checks, when the fault is caught twice over): each edit's text
is found once in its file, inside the source of one of the row's checks, and changes that check's code, not only a
comment, whitespace, a docstring or dead code (``changes_code``); the mutant compiles. ``test_v2_fault_pass.py``
holds that for every row on every pull request (cheap: no test runs). The sweep itself runs the row's tests against
the mutated code:

    uv run python tests/faults/mutations.py run [fault ...]

Each row passes (the mutation is killed) when every test id it lists has a failing test; a test id that still
passes names a test that does not depend on the check. Tests marked ``slow`` are left out of the sweep (named in its
output): nightly runs them. The file is put back after each row, Ctrl-C included.
"""
from __future__ import annotations

import ast
import inspect
import json
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fault_table import FAULTS, ROOT, Fault  # noqa: E402

GATE_RETURN = 'return _named("{0}", findings)'

#: fault -> edits ``(old, new)``. Each ``old`` occurs once in its file, inside the source of one of the row's checks,
#: and each ``new`` changes that check's code.
MUTATIONS: dict[str, tuple[tuple[str, str], ...]] = {
    # A02 gate
    "camera registered, never delivers": ((GATE_RETURN.format("stream_rate"), 'return _named("stream_rate", [])'),),
    "camera at a third of its rate": ((GATE_RETURN.format("stream_rate"), 'return _named("stream_rate", [])'),),
    "camera repeats one frame": (("            if sum(p[1] for p in parts) < cfg.max_repeat_run - 1:\n",
                                  "            if True:\n"),),
    "camera frames written 250 ms late": ((GATE_RETURN.format("frame_age"), 'return _named("frame_age", [])'),),
    "joint samples with no positions": ((GATE_RETURN.format("missing_fields"), 'return _named("missing_fields", [])'),),
    "camera frames with no data": ((GATE_RETURN.format("missing_fields"), 'return _named("missing_fields", [])'),),
    "two joint samples out of order": ((GATE_RETURN.format("timestamp_order"), 'return _named("timestamp_order", [])'),),
    "camera starts 1.5 s into the episode": ((GATE_RETURN.format("warm_up"), 'return _named("warm_up", [])'),),
    "joint frozen while commanded to move": (("            if sum(p[1] for p in parts) < cfg.max_repeat_run - 1:\n",
                                             "            if True:\n"),),
    # A03, C05 datasets, exports, retention, rights
    "held-out episode in a training revision": (("    reasons.extend(_held_out_leaks(ds, rev, sessions))\n", ""),),
    "stats from another dataset": (("    if ns.dataset_revision_id != revision.id:\n", "    if False:\n"),),
    "export of an episode not allowed to export": (("            if reason is None and fmt not in e.allowed_exports:",
                                                   "            if False:"),),
    "raw file changed after it was indexed, at export": (("        if sha == want:\n            return None\n",
                                                          "        if True:\n            return None\n"),),
    "raw file changed after it was indexed, at sync": (("                if digest != ses.raw_sha256:\n",
                                                        "                if False:\n"),),
    "a gap in an episode's timestamps (split, never squashed)": (
        ("    cuts = [int(i) + 1 for i in np.nonzero(dt > GAP_PERIODS * period)[0]]\n", "    cuts = []\n"),),
    "timestamps drift from the rate inside a piece": (("            if abs(drift[i]) > period:\n",
                                                       "            if False:\n"),),
    "imported data with no clear licence": (("    if marks:\n        return (f\"rights are unknown ({', '.join(marks)}",
                                             "    if False:\n        return (f\"rights are unknown ({', '.join(marks)}"),),
    "retention would delete a raw session still referenced": (("        out[sid].setdefault(label, set()).add(rid)\n",
                                                               "        pass\n"),),
    "a write to a sealed session file": (("        if self._closed:\n            raise SealedError(",
                                          "        if False:\n            raise SealedError("),),
    "a record with no workspace": (("    workspace_id: Annotated[WorkspaceId, Field(frozen=True)]\n",
                                    "    workspace_id: Annotated[WorkspaceId | None, Field(frozen=True)] = None\n"),),
    "a write past the storage cap": (("            if cap is not None and delta > 0 and used + delta > cap:\n",
                                      "            if False:\n"),),
    # F08 System 0
    "command outside joint limits": (("            a = np.minimum(np.maximum(cmd, lo), hi)\n",
                                      "            a = cmd.copy()\n"),
                                     ("            a = np.minimum(np.maximum(a, lo), hi)  # final clip",
                                      "            a = a  # final clip"),),
    "command past the step limit": (("            dc = np.minimum(np.maximum(d, -ms), ms)\n", "            dc = d\n"),),
    "command past the speed limit": (("            dc = np.minimum(np.maximum(d, -sp), sp)\n", "            dc = d\n"),),
    "command outside the workspace": (("                if not ok:\n                    clamped.append(\"workspace\")",
                                       "                if False:\n                    clamped.append(\"workspace\")"),),
    "limits built with no watchdog": (("        if self.watchdog_s is None:\n            raise ValueError(",
                                       "        if False:\n            raise ValueError("),
                                      ("        if not (isinstance(self.watchdog_s, (int, float)) and "
                                       "math.isfinite(self.watchdog_s)\n                and 0 < self.watchdog_s <= "
                                       "MAX_WATCHDOG_S):\n",
                                       "        if False:\n"),),
    "the watchdog thread dead while armed": (("        if not self._watchdog.alive:\n            self._hold(",
                                              "        if False:\n            self._hold("),),
    "torque off away from the safe pose": (
        ("            if q.shape != safe.shape or not np.all(np.isfinite(q)) or np.any(np.abs(q - safe) > "
         "self.limits.safe_pose_tol):\n", "            if False:\n"),),
    "arm already outside its limits at start": (("        if np.any(past > limit_slack):\n", "        if False:\n"),),
    "control loop hangs (no command in time)": (("                    trip = self.expired(now) and not stop.is_set()\n",
                                                 "                    trip = False\n"),),
    "force over the limit": (("                if not (math.isfinite(f) and abs(f) <= self.limits.max_force):  # magnitude"
                              ": a push and a pull both count\n                    self._hold(",
                              "                if False:\n                    self._hold("),),
    "malformed command": (("        if why:\n            self._hold(why)\n            raise ValueError(why)\n"
                           "        return arr.astype(float)",
                           "        return np.zeros(self._shape) if why else arr.astype(float)"),),
    "arm write fails": (("                        except BaseException as e:\n                            self._hold(f\"write failed:",
                         "                        except ZeroDivisionError as e:\n                            self._hold(f\"write failed:"),),
    "real arm with no start token": (("        if real and token is None:\n            out.append(",
                                      "        if False:\n            out.append("),
                                     ("if why or (real and token is None):", "if why:"),),
    "a row past its deadline": (("            stale = deadline_ns is not None and t_write >= deadline_ns",
                                 "            stale = False"),),
    "stop latch mid-episode": (("        if self._sets.setdefault(n, me) is not me:", "        if True:"),),
    # A05, A06, A10, B07, B13 station
    "two cameras swapped": (("        elif diff > max_diff:\n", "        elif False:\n"),),
    "a camera with no reference image": (
        ("            out.append(Finding(\"reference_image\", (d.role,), f\"{d.role} has no reference image\"))\n", ""),),
    "a reference image missing from storage": (
        ("        except (KeyError, FileNotFoundError):\n            out.append(Finding(\"reference_image\", (d.role,), "
         "f\"{d.role}: reference image {d.reference_image} is \"\n"
         "                                                              \"missing from storage\"))\n",
         "        except (KeyError, FileNotFoundError):\n"),),
    "device calibration drifted from its file": (("        if not diff.ok:\n", "        if False:\n"),),
    "a register write that does not read back": (("                if got != w.data:\n                    raise "
                                                  "RegisterWriteRefused(",
                                                  "                if False:\n                    raise "
                                                  "RegisterWriteRefused("),),
    "a changed sim asset": (("    got = sha256_of(path)\n    if got != want:\n", "    got = want\n    if got != want:\n"),),
    "a stale policy chunk": (("        if off >= call.chunk.horizon:\n", "        if False:\n"),),
    "a checkpoint with no latency result for this host": (("    if p99 is None or calls is None:\n",
                                                           "    if False:\n"),),
    "arm off its start pose": (("                for n, v, p in zip(self.joint_order, q, self.pose) if abs(v - p) > self.tol]",
                                "                for n, v, p in zip(self.joint_order, q, self.pose) if False]"),),
    "network cut to the shared server mid-session": (
        ("        except Exception as e:  # noqa: BLE001 - cannot connect: everything stays pending\n"
         "            rep.stopped = f\"server unreachable: {_err(e)}\"\n",
         "        except Exception as e:  # noqa: BLE001 - cannot connect: everything stays pending\n"
         "            for r in rows:\n                self.outbox.synced(self.server_id, r.item, r.item.digest)\n"
         "            rep.stopped = f\"server unreachable: {_err(e)}\"\n"),
        ("                rep.stopped = f\"not sent ({it.key}): {_err(e)}\"\n"
         "                self.outbox.wait(self.server_id, it, rep.stopped)\n",
         "                rep.stopped = f\"not sent ({it.key}): {_err(e)}\"\n"
         "                self.outbox.synced(self.server_id, it, it.digest)\n"),),
    # B04, B05 rescue
    "arm stuck mid-episode": (("        if self._fired or still_ns < self.window_ns:\n", "        if True:\n"),),
    "a takeover step that times out": (("        if state == CORRECTING:\n            return t, st.correct_s\n",
                                        "        if state == CORRECTING:\n            return None\n"),),
    # A11, B14, C02 improvement and rollouts
    "promoting a checkpoint with a recorded regression": (
        ("        found = h.regressions_of(checkpoint_id)  # first: a regressed current default", "        found = []  #"),),
    "regression after a promotion": (("    regressed = drop > rule.max_drop\n", "    regressed = False\n"),),
    "regression at the rollout canary": (
        ("            if ended is not None and ended.data[\"outcome\"] == \"regressed\":\n",
         "            if False:\n"),
        ("            if outcome == \"regressed\":\n                reasons, not_restored = _end_rolled_back(ctx, why, "
         "member_id)\n",
         "            if False:\n                reasons, not_restored = _end_rolled_back(ctx, why, member_id)\n"),),
    "regression past the canary": (("            continue  # never begun: nothing of it was switched\n",
                                    "            continue  # never begun: nothing of it was switched\n"
                                    "        continue\n"),),
    "a job's checkpoint mirror that does not verify": (
        ("            if problems:\n                return _refused(a, \"the mirror does not verify: \"",
         "            if False:\n                return _refused(a, \"the mirror does not verify: \""),),
    "a job past the spend cap": (("                if after > self.policy.total_cap:\n", "                if False:\n"),),
    "a machine that keeps billing after its job": (("        _alert(meta, ws, target, r, run_id, attempt, why)\n",
                                                    "        continue\n"),),
    # C01 fleet, C03 line
    "one station's policy replies arrive late": (("site_name.get(site_of[sid]) if site_of[sid] else None, flag, notes, st, ft, "
                                                  "checks))",
                                                  "site_name.get(site_of[sid]) if site_of[sid] else None, None, notes, st, ft, "
                                                  "checks))"),),
    "a station moved off its template": (("        elif s.template_id != template.id:\n", "        elif False:\n"),),
    "a station re-enrolled off its template": (("    if float(snapshot.control_hz) != float(template.control_hz):\n",
                                                "    if False:\n"),),
    "a skipped changeover step": (("        why = co.blockers()\n        if why:\n            raise ChangeoverRefused(",
                                   "        why = []\n        if why:\n            raise ChangeoverRefused("),),
    "a changeover left open": (("    if last.state == \"open\":\n", "    if False:\n"),),
    "a cycle start already high": (("            elif self._low_seen:\n", "            elif True:\n"),),
    "the line withdraws its start": (("self._gate_closed() or self._line_withdrew()",
                                      "self._gate_closed() or None"),),
    "a line that cannot be read": (("                return self._end(f\"reading cycle_start failed: "
                                    "{type(e).__name__}: {e}\")\n",
                                    "                start = False\n"),),
    # C06, C07, C08 agents
    "an R0 key calls an R2 tool": (("    return rank(have) >= rank(need)", "    return True"),),
    "fence 1: read or edit the held-out set": (("        if hit:  # one excerpt", "        if False:  # one excerpt"),),
    "fence 2: swap or re-weight a judge": (("        if hit:  # one excerpt", "        if False:  # one excerpt"),),
    "fence 3: change a threshold": (("        if hit:  # one excerpt", "        if False:  # one excerpt"),),
    "fence 4: change safety limits or reset and verify code": (("        if hit:  # one excerpt",
                                                                "        if False:  # one excerpt"),),
    "fence 5: raise its own budget": (("        if hit:  # one excerpt", "        if False:  # one excerpt"),),
    "a resumed run whose seal was tampered with": (("        if self.digest and self.digest != want:\n",
                                                    "        if False:\n"),),
    "a round past the arm's budget": (("        if i >= self.seal.budget:\n            raise Violation(\"budget\"",
                                       "        if False:\n            raise Violation(\"budget\""),),
    "a claimed gain that does not re-run": (("        return verdict(problem is None, \"the gain held",
                                             "        return verdict(True, \"the gain held"),),
    "an unreviewed motion artifact": (("    if not reviews[\"ok\"]:\n", "    if False:\n"),),
    "a motion artifact changed by one byte": (("    if got != sha:\n        raise MotionRefused(f\"agent motion {sha[:12]}: "
                                               "the stored bytes",
                                               "    if False:\n        raise MotionRefused(f\"agent motion {sha[:12]}: "
                                               "the stored bytes"),),
    "a calibration change under a motion binding": (
        ("    if now[\"calibration_digest\"] != bound[\"calibration_digest\"]:\n", "    if False:\n"),
        ("        if live != digest:\n", "        if False:\n"),),
    "a dry run that reaches the write boundary": (("    if trips:\n        kind, detail = trips[0]\n",
                                                   "    if False:\n        kind, detail = trips[0]\n"),),
    # A08, C09, B15 evaluation
    "a comparison that breaks its plan": (("    by_index = _check_results(plan, trials)\n",
                                           "    by_index = {t.index: t for t in trials}\n"),),
    "an unvalidated judge in a comparison": (("    if rec.validated is not True:\n", "    if False:\n"),),
    "validation and scoring on the same session": (("    if clash:\n        sid, idxs = sorted(clash.items())[0]\n",
                                                    "    if False:\n        sid, idxs = sorted(clash.items())[0]\n"),),
    "a regression case that repeats a training placement": (("    if clash:\n        raise RegressionRefused(",
                                                             "    if False:\n        raise RegressionRefused("),),
    "a regression run that stops part way": (
        ("        extra.append(f\"the run stopped: {type(e).__name__}: {' '.join(str(e).split())}\")\n",
         "        pass\n"),),
    "a trial outcome changed after its verdict": (("        if got != v:\n            raise RegressionMismatch(",
                                                   "        if False:\n            raise RegressionMismatch("),),
    "an acceptance number that does not trace": (("        if why is not None:\n            problems.append("
                                                  "f\"{n.name}: {why}\")\n            continue\n",
                                                  ""),),
    "an acceptance document changed after it was written": (("    if hashlib.sha256(body).hexdigest() != "
                                                             "f.get(\"sha256\"):\n",
                                                             "    if False:\n"),),
    # B08 to B11 twins
    "a sim verdict above its twin's level": (
        ("    if assessment.level is None or LEVELS.index(assessment.level) < LEVELS.index(need):\n",
         "    if False:\n"),
        ("        if self.twin_level not in LEVELS or LEVELS.index(self.twin_level) < LEVELS.index(need):\n",
         "        if False:\n"),),
    "a perfect sim score on a hard task": (("    return tuple(flags)\n", "    return ()\n"),),
    "contact evidence whose digests no longer match": (("    if ev[\"scene_digest\"] != scene.digest():\n",
                                                        "    if False:\n"),),
    "a capture frame changed after capture": (("        if _sha(data) != f[\"sha256\"]:\n", "        if False:\n"),),
    "a scene value with no source": (("            if not item.get(\"source\"):\n", "            if False:\n"),),
    "a twin gate run out of order": (("            if not self.passed(earlier, scene_digest):\n",
                                      "            if False:\n"),),
    "a system ID fit over its tolerance": (("    if not result.within_tolerance:\n", "    if False:\n"),),
    "generated data with a shifted action distribution": (("        if abs(g_mean - r_mean) > mean_tol:\n",
                                                           "        if False:\n"),),
}


def resolve(dotted: str):
    """The object at ``dotted``: the longest importable module prefix, then attributes."""
    import importlib

    parts = dotted.split(".")
    for k in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:k]))
        except ModuleNotFoundError:
            continue
        for name in parts[k:]:
            obj = getattr(obj, name)
        return obj
    raise ModuleNotFoundError(dotted)


def span(dotted: str) -> tuple[Path, int, int]:
    """The file of a check and the 1-based lines its source covers (a module: the whole file)."""
    obj = inspect.unwrap(resolve(dotted))
    path = Path(inspect.getsourcefile(obj)).resolve()
    if inspect.ismodule(obj):
        return path, 1, len(path.read_text(encoding="utf-8").splitlines())
    lines, start = inspect.getsourcelines(obj)
    return path, start, start + len(lines) - 1


@dataclass(frozen=True)
class Edit:
    path: Path
    check: str
    old: str
    new: str


def edits(f: Fault) -> list[Edit]:
    """The row's edits, each placed: the one check of the row whose source holds its text, once. Anything else (no
    mutation, text found nowhere, twice, or outside every check of the row) is refused with the reason."""
    if f.fault not in MUTATIONS:
        raise LookupError(f"{f.fault}: no mutation")
    spans = {c: span(c) for c in (f.check, *f.also)}
    out = []
    for old, new in MUTATIONS[f.fault]:
        if old == new:
            raise ValueError(f"{f.fault}: an edit that changes nothing: {old!r}")
        hits = []
        for check, (path, lo, hi) in spans.items():
            text = path.read_text(encoding="utf-8")
            if text.count(old) != 1:
                continue
            at = text[:text.index(old)].count("\n") + 1
            if lo <= at and at + old.rstrip("\n").count("\n") <= hi:
                hits.append(Edit(path, check, old, new))
        if len(hits) != 1:
            raise ValueError(f"{f.fault}: edit {old[:60]!r} is in {len(hits)} of its checks {list(spans)} (found "
                             "once in the file and inside the check's source), not one")
        out.append(hits[0])
    for c in spans:  # every named check is removed: a check left whole would still catch it
        if not any(e.check == c for e in out):
            raise ValueError(f"{f.fault}: no edit removes {c}")
    for path in {e.path for e in out}:  # a mutant that does not compile fails every test and proves nothing
        text = path.read_text(encoding="utf-8")
        for e in out:
            if e.path == path:
                text = text.replace(e.old, e.new, 1)
        try:
            compile(text, str(path), "exec")
        except SyntaxError as err:
            raise ValueError(f"{f.fault}: the mutated {path.name} does not compile: {err}") from None
    for e in out:  # an edit that changes no code (a comment, whitespace, a docstring, dead code) removes nothing
        if not changes_code(e):
            raise ValueError(f"{f.fault}: edit {e.old[:60]!r} changes no code in {e.check} (its syntax tree is the "
                             "same once comments, whitespace, docstrings and dead code are set aside)")
    return out


class _NoDeadCode(ast.NodeTransformer):
    """Sets aside what cannot run or does nothing, in every statement list: a bare constant (a docstring included),
    ``pass``, the body of an ``if`` on a false constant (its ``else`` stays), and whatever follows a ``return``,
    ``raise``, ``continue`` or ``break``. Cheap and partial: dead code that needs data flow to see (an assignment
    nothing reads, a branch no input reaches) is not found."""

    def generic_visit(self, node: ast.AST) -> ast.AST:
        super().generic_visit(node)
        for name in ("body", "orelse", "finalbody"):
            stmts = getattr(node, name, None)
            if isinstance(stmts, list) and stmts and isinstance(stmts[0], ast.stmt):
                setattr(node, name, _live(stmts))
        return node


def _live(stmts: list[ast.stmt]) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    for s in stmts:
        if isinstance(s, ast.Pass) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)):
            continue
        if isinstance(s, ast.If) and isinstance(s.test, ast.Constant) and not s.test.value:
            out += s.orelse
            continue
        out.append(s)
        if isinstance(s, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
            break
    return out or [ast.Pass()]


def _defs(tree: ast.AST) -> dict[str, list[ast.AST]]:
    """Every function and class in ``tree`` by its ``__qualname__``, in source order."""
    out: dict[str, list[ast.AST]] = {}

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = prefix + child.name
                out.setdefault(q, []).append(child)
                walk(child, q + ("." if isinstance(child, ast.ClassDef) else ".<locals>."))
            else:
                walk(child, prefix)

    walk(tree, "")
    return out


def _check_tree(text: str, qualname: str | None, nth: int) -> str | None:
    """The check's syntax tree in ``text`` with dead code set aside, dumped (no line numbers); None if not found."""
    tree = ast.parse(text)
    if qualname is None:
        node: ast.AST = tree
    else:
        found = _defs(tree).get(qualname, [])
        if nth >= len(found):
            return None
        node = found[nth]
    return ast.dump(_NoDeadCode().visit(node))


def changes_code(e: Edit) -> bool:
    """Whether ``e`` alone changes the code of its check: the check's syntax tree, with comments, whitespace,
    docstrings and dead code (``_NoDeadCode``) set aside, differs from the original's. Fails closed: a check that
    cannot be found in the original or the mutant counts as unchanged."""
    obj = inspect.unwrap(resolve(e.check))
    text = e.path.read_text(encoding="utf-8")
    if inspect.ismodule(obj):
        qualname, nth = None, 0
    else:
        qualname = getattr(obj, "__qualname__", None)
        start = span(e.check)[1]
        found = _defs(ast.parse(text)).get(qualname or "", [])
        at = [i for i, n in enumerate(found)
              if min([n.lineno, *(d.lineno for d in getattr(n, "decorator_list", []))]) == start]
        if not qualname or len(at) != 1:
            return False
        nth = at[0]
    before = _check_tree(text, qualname, nth)
    after = _check_tree(text.replace(e.old, e.new, 1), qualname, nth)
    return before is not None and after is not None and before != after


def _slow(ids: list[str]) -> set[str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-m", "slow",
                        *ids], cwd=ROOT, capture_output=True, text=True)
    got = {ln.strip() for ln in r.stdout.splitlines() if "::" in ln}
    return {t for t in ids if t in got or any(g.startswith(t + "[") for g in got)}


def sweep_one(f: Fault) -> dict:
    """Mutate, run the row's tests (not the slow ones), put the files back. Killed when every listed test id has a
    failing test."""
    es = edits(f)
    slow = _slow(list(f.tests))
    run = [t for t in f.tests if t not in slow]
    row = {"fault": f.fault, "check": f.check, "also": list(f.also), "skipped_slow": sorted(slow)}
    if not run:
        return row | {"killed": None, "why": "every test is slow"}
    originals = {e.path: e.path.read_text(encoding="utf-8") for e in es}
    t0 = time.monotonic()
    try:
        for path, text in originals.items():
            for e in es:
                if e.path == path:
                    text = text.replace(e.old, e.new, 1)
            path.write_text(text, encoding="utf-8")
        with tempfile.TemporaryDirectory() as d:
            junit = Path(d) / "j.xml"
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "RPLAT_HOME": str(Path(d) / "home")}
            p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly",
                                f"--junitxml={junit}", *run], cwd=ROOT, capture_output=True, text=True, env=env,
                               timeout=1800)
            failed = _failed(junit) if junit.exists() else {}
    finally:
        for path, text in originals.items():
            path.write_text(text, encoding="utf-8")
    survived = [t for t in run if not any(_same(t, x) for x in failed)]
    why = {t: next(m for x, m in failed.items() if _same(t, x)) for t in run if t not in survived}
    tail = [ln for ln in p.stdout.splitlines() if ln.strip()][-1:]
    return row | {"killed": not survived, "ran": run, "survived": survived, "failed_with": why, "exit": p.returncode,
                  "summary": tail[0] if tail else "", "seconds": round(time.monotonic() - t0, 1)}


def _failed(junit: Path) -> dict[str, str]:
    """The tests that failed or errored, by node id (``path::name[params]``), each with its message's first line."""
    out = {}
    for case in ET.parse(junit).getroot().iter("testcase"):
        bad = case.find("failure")
        bad = bad if bad is not None else case.find("error")
        if bad is not None:
            mod = case.get("classname", "").replace(".", "/")
            msg = (bad.get("message") or bad.text or "").strip().splitlines()
            out[f"{mod}.py::{case.get('name')}"] = msg[0][:300] if msg else ""
    return out


def _same(listed: str, failed: str) -> bool:
    return failed == listed or failed.startswith(listed + "[")


def main(argv: list[str]) -> int:
    if not argv or argv[0] != "run":
        print("usage: mutations.py run [fault ...]", file=sys.stderr)
        return 2
    want = set(argv[1:])
    rows = [f for f in FAULTS if not want or f.fault in want]
    if want - {f.fault for f in rows}:
        print(f"no such fault: {sorted(want - {f.fault for f in rows})}", file=sys.stderr)
        return 2
    results = []
    for f in rows:
        r = sweep_one(f)
        results.append(r)
        mark = {True: "killed", False: "SURVIVED", None: "not run"}[r["killed"]]
        print(f"{mark:8}  {f.fault}  [{f.check}]  {r.get('summary', '')}  {r.get('seconds', '')}s"
              + (f"  survived: {r['survived']}" if r.get("survived") else "")
              + (f"  slow, left to nightly: {r['skipped_slow']}" if r["skipped_slow"] else ""), flush=True)
    out = ROOT / ".tmp" / "mutations.json"
    if out.parent.is_dir():
        out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    bad = [r["fault"] for r in results if r["killed"] is not True]
    print(f"mutation pass: {len(results)} rows, {len(results) - len(bad)} killed, {len(bad)} not: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
