"""Perf box for F06: build and serialize 10,000 frame records. Fails above 1 s."""

import time

from rplat.schema import Frame, new_id

BUDGET_S = 1.0


def build_and_serialize(n=10_000, joints=6):
    ws, ses, pc = new_id("ws"), new_id("ses"), new_id("pc")
    out = []
    for i in range(n):
        f = Frame(
            workspace_id=ws,
            session_id=ses,
            arm="follower_left",
            step=i,
            sequence=i,
            log_time_ns=i * 33_333_333,
            publish_time_ns=i * 33_333_333,
            write_time_ns=i * 33_333_333 + 900,
            applied_time_ns=i * 33_333_333 + 400,
            commanded=[0.1 * j for j in range(joints)],
            applied=[0.1 * j for j in range(joints)],
            control_source="policy",
            takeover_phase="autonomous",
            policy_call_id=pc,
            chunk_offset=i % 50,
            flags=[],
        )
        out.append(f.model_dump_json())
    return out


def test_10k_frames_build_and_serialize_under_budget():
    build_and_serialize(200)  # warm up
    t0 = time.perf_counter()
    out = build_and_serialize()
    dt = time.perf_counter() - t0
    assert len(out) == 10_000
    assert dt < BUDGET_S, f"10,000 frames took {dt:.3f} s, budget {BUDGET_S} s"
