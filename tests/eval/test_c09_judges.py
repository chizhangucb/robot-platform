"""C09 judges: human label, value model and VLM. Each says unknown, naming why, rather than guess."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from rplat import slots
from rplat.adapters.judge import vlm as V
from rplat.adapters.judge.value import ValueJudge
from rplat.slots import Evidence

TRAY = [0.141, 0.162, 0.0]


def ev(facts=None, images=None):
    return Evidence("ep_0000000000000000", "ball_into_tray", facts or {}, images or {})


# ---------------------------------------------------------------- human


@pytest.mark.parametrize(
    "facts,want",
    [
        ({"human_label": "success", "labeler": "mem_1"}, "success"),
        ({"human_label": "failure", "labeler": "mem_1"}, "failure"),
        ({"human_label": "success", "labeler": "  "}, "unknown"),
        ({"human_label": "success", "labeler": None}, "unknown"),
        ({"human_label": "Success", "labeler": "mem_1"}, "unknown"),
        ({"human_label": True, "labeler": "mem_1"}, "unknown"),
        ({"labeler": "mem_1"}, "unknown"),
    ],
)
def test_human_judge_takes_only_a_named_persons_success_or_failure(facts, want):
    v = slots.create("judge", "human").judge(ev(facts))
    assert v.outcome == want and v.reason


def test_human_judge_is_a_person_kind():
    assert slots.get("judge", "human").KIND == "person"


# ---------------------------------------------------------------- value


def test_value_judge_scores_the_end_state():
    j = ValueJudge()
    ok = j.judge(ev({"ball_pos": [0.14, 0.16, 0.024], "tray_pos": TRAY, "ball_speed": 0.0, "settled_s": 0.5}))
    assert ok.outcome == "success" and 0.5 < ok.confidence <= 1
    fell = j.judge(ev({"ball_pos": [0.14, 0.16, -0.3], "tray_pos": TRAY, "ball_speed": 0.0, "settled_s": 0.5}))
    assert fell.outcome == "failure"


@pytest.mark.parametrize(
    "bad",
    [
        {"tray_pos": TRAY, "ball_speed": 0.0, "settled_s": 0.5},
        {"ball_pos": [0.14, 0.16, float("nan")], "tray_pos": TRAY, "ball_speed": 0.0, "settled_s": 0.5},
        {"ball_pos": [0.14, 0.16, 0.024], "tray_pos": TRAY, "ball_speed": -1.0, "settled_s": 0.5},
        {"ball_pos": [0.14, 0.16, 0.024], "tray_pos": TRAY, "ball_speed": True, "settled_s": 0.5},
        {"ball_pos": "0.14,0.16", "tray_pos": TRAY, "ball_speed": 0.0, "settled_s": 0.5},
        {"ball_pos": [0.14, 0.16, 0.024], "tray_pos": TRAY, "ball_speed": 0.0},
    ],
)
def test_value_judge_with_a_missing_or_bad_feature_is_unknown(bad):
    v = ValueJudge().judge(ev(bad))
    assert v.outcome == "unknown" and "needs" in v.reason


def test_value_judge_abstains_near_one_half():
    j = ValueJudge(weights={"dist_xy": 0.0, "speed": 0.0, "settled": 0.0, "fell": 0.0}, bias=0.1, abstain=0.1)
    v = j.judge(ev({"ball_pos": [0, 0, 0], "tray_pos": TRAY, "ball_speed": 0.0, "settled_s": 0.0}))
    assert v.outcome == "unknown" and "too close to call" in v.reason


@pytest.mark.parametrize(
    "kw",
    [
        {"weights": {"dist_xy": 1.0}},
        {"weights": {"dist_xy": 1.0, "speed": 1.0, "settled": 1.0, "fell": 1.0, "colour": 1.0}},
        {"weights": {"dist_xy": float("inf"), "speed": 1.0, "settled": 1.0, "fell": 1.0}},
        {"bias": float("nan")},
        {"bias": "2"},
        {"abstain": 0.5},
        {"abstain": -0.1},
    ],
)
def test_value_judge_refuses_a_bad_model(kw):
    with pytest.raises(ValueError):
        ValueJudge(**kw)


def test_value_is_a_probability_even_at_extreme_logits():
    j = ValueJudge(weights={"dist_xy": -1e6, "speed": 0.0, "settled": 0.0, "fell": 0.0})
    p = j.value({"ball_pos": [1.0, 1.0, 0.0], "tray_pos": TRAY, "ball_speed": 0.0, "settled_s": 0.0})
    assert p is not None and math.isfinite(p) and 0.0 <= p < 1e-9


# ---------------------------------------------------------------- vlm


def test_real_vlm_is_unavailable_without_its_key_and_names_it(monkeypatch):
    monkeypatch.delenv(V.KEY_ENV, raising=False)
    ok, why = slots.get("judge", "vlm").available()
    assert not ok and why == f"missing env {V.KEY_ENV}"


def test_real_vlm_never_asks_without_a_key(monkeypatch):
    monkeypatch.delenv(V.KEY_ENV, raising=False)

    def no_network(*a, **k):
        raise AssertionError("the network was touched")

    monkeypatch.setattr("urllib.request.OpenerDirector.open", no_network)
    v = V.VLMJudge().judge(ev(images={"cam_top": np.zeros((2, 2, 3), np.uint8)}))
    assert v.outcome == "unknown" and f"missing env {V.KEY_ENV}" in v.reason


def test_real_vlm_without_images_is_unknown_and_asks_nothing(monkeypatch):
    called = []
    monkeypatch.setattr(V.VLMJudge, "_ask", lambda self, m: called.append(m) or "")
    v = V.VLMJudge().judge(ev({"in_tray": True}))
    assert v.outcome == "unknown" and "no camera images" in v.reason and not called


def test_real_vlm_endpoint_errors_are_unknown_and_never_carry_the_key(monkeypatch):
    import urllib.error

    monkeypatch.setenv(V.KEY_ENV, "dummy-test-key")

    def refuse(opener, req, timeout):
        assert req.full_url == V.ENDPOINT and req.get_header("Authorization") == "Bearer dummy-test-key"
        raise urllib.error.HTTPError(req.full_url, 401, "no", {}, None)

    monkeypatch.setattr("urllib.request.OpenerDirector.open", refuse)
    v = V.VLMJudge().judge(ev(images={"cam_top": np.zeros((2, 2, 3), np.uint8)}))
    assert v.outcome == "unknown" and "HTTP 401" in v.reason and "dummy-test-key" not in v.reason


@pytest.mark.parametrize("kw", [{"model": ""}, {"timeout_s": 0}, {"timeout_s": True}])
def test_real_vlm_refuses_bad_settings(kw):
    with pytest.raises(ValueError):
        V.VLMJudge(**kw)


def test_the_key_can_only_go_to_openrouter():
    """A judge record's config cannot point the key at another host: there is no endpoint setting."""
    with pytest.raises(TypeError):
        V.VLMJudge(endpoint="https://elsewhere.example/v1")


@pytest.mark.parametrize(
    "reply,want",
    [
        ('{"outcome": "success", "confidence": 0.8, "reason": "ball in tray"}', "success"),
        ('```json\n{"outcome": "failure", "confidence": 0.7, "reason": "ball on table"}\n```', "failure"),
        ('{"outcome": "unknown", "confidence": 0.2, "reason": "tray hidden"}', "unknown"),
        ('{"outcome": "yes", "confidence": 0.8, "reason": "x"}', "unknown"),
        ('{"outcome": "success", "confidence": 1.5, "reason": "x"}', "unknown"),
        ('{"outcome": "success", "confidence": "high", "reason": "x"}', "unknown"),
        ('{"outcome": "success", "confidence": true, "reason": "x"}', "unknown"),
        ('{"outcome": "success", "confidence": NaN, "reason": "x"}', "unknown"),
        ('{"outcome": "success", "confidence": 0.9, "reason": ""}', "unknown"),
        ('["success"]', "unknown"),
        ("The ball is in the tray, success.", "unknown"),
        ("", "unknown"),
        (None, "unknown"),
    ],
)
def test_vlm_reply_parsing_takes_only_one_well_formed_answer(reply, want):
    v = V.parse_reply(reply)
    assert v.outcome == want and v.reason
    if want == "unknown":
        assert v.confidence == 0.0


def test_fake_vlm_runs_the_real_prompt_and_parsing():
    j = slots.create("judge", "fake_vlm")
    img = np.full((3, 5, 3), 200, np.uint8)
    v = j.judge(ev({"success_criteria": "ball rests in the tray"}, {"cam_top": img, "cam_side": img}))
    assert v.outcome == "success"
    msgs = j.asked[-1]
    assert msgs[0]["role"] == "system" and "JSON" in msgs[0]["content"]
    parts = msgs[1]["content"]
    assert "ball rests in the tray" in parts[0]["text"]
    assert [p["text"] for p in parts if p["type"] == "text"][1:] == ["camera cam_side:", "camera cam_top:"]
    dark = j.judge(ev(images={"cam_top": img, "cam_side": np.zeros((3, 5, 3), np.uint8)}))
    assert dark.outcome == "failure"


def test_fake_vlm_with_a_bad_image_or_a_bad_reply_is_unknown():
    j = slots.create("judge", "fake_vlm")
    assert j.judge(ev(images={"cam": np.zeros((2, 2), np.uint8)})).outcome == "unknown"
    assert j.judge(ev(images={"cam": np.zeros((2, 2, 3), np.float32)})).outcome == "unknown"
    assert j.asked == []  # refused before the model was asked
    bad = slots.create("judge", "fake_vlm", reply="I think it worked")
    assert bad.judge(ev(images={"cam": np.zeros((2, 2, 3), np.uint8)})).outcome == "unknown"


def test_png_round_trips_the_pixels():
    import zlib

    img = (np.arange(4 * 3 * 3) % 256).astype(np.uint8).reshape(4, 3, 3)
    data = V.png(img)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    idat = data[data.index(b"IDAT") + 4 : data.index(b"IEND") - 8]
    rows = zlib.decompress(idat)
    assert len(rows) == 4 * (1 + 3 * 3)
    assert b"".join(rows[r * 10 + 1 : (r + 1) * 10] for r in range(4)) == img.tobytes()
    assert V._png_mean(data) == pytest.approx(float(img.mean()))


def test_vlm_message_never_holds_the_key(monkeypatch):
    monkeypatch.setenv(V.KEY_ENV, "dummy-test-key")
    msgs = V.messages(ev(images={"cam": np.zeros((2, 2, 3), np.uint8)}))
    assert "dummy-test-key" not in json.dumps(msgs)


def test_a_redirect_is_never_followed_with_the_key():
    import urllib.request

    handler = V._no_redirect_handler()()
    req = urllib.request.Request(V.ENDPOINT, headers={"Authorization": "Bearer dummy-test-key"})
    assert handler.redirect_request(req, None, 302, "Found", {}, "https://elsewhere.example/") is None
