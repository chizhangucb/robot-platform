"""VLM judge: a vision-language model looks at the episode's camera images and says whether the task is done.

The real adapter asks a hosted model through OpenRouter's chat completions endpoint (plain HTTPS, no vendor SDK). It
needs ``OPENROUTER_API_KEY`` and is listed as unavailable without it; nothing here reads a key from a file. The
model must answer with one JSON object, ``{"outcome": ..., "confidence": ..., "reason": ...}``. Anything else, a
network error, a refusal, no images, is unknown with the reason named, never a guess.

``fake_vlm`` runs the same prompt and reply parsing over an in-memory stand-in for the model, for tests.
"""
from __future__ import annotations

import base64
import json
import math
import os
import struct
import zlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from rplat.slots import Evidence, Judge, Verdict, register

KEY_ENV = "OPENROUTER_API_KEY"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
#: a placeholder pick until Chi names the model for the first paid run (PR body, "Needs Chi")
DEFAULT_MODEL = "google/gemini-2.5-flash"
TIMEOUT_S = 60.0
OUTCOMES = ("success", "failure", "unknown")

SYSTEM_PROMPT = (
    "You judge whether a robot finished a task, from the camera images taken at the end of one attempt. "
    "Reply with exactly one JSON object and nothing else: "
    '{"outcome": "success" or "failure" or "unknown", "confidence": a number from 0 to 1, "reason": a short '
    'sentence}. Say "unknown" when the images do not show whether the task is done.')


class VLMUnavailable(RuntimeError):
    """The model could not be asked or gave no answer (network, HTTP error, empty reply)."""


def png(image: Any) -> bytes:
    """An HxWx3 uint8 array (anything with ``shape``, ``dtype`` and ``tobytes``) as PNG bytes. Anything else is
    refused (ValueError) by name."""
    shape, dtype = getattr(image, "shape", None), str(getattr(image, "dtype", ""))
    if not (isinstance(shape, tuple) and len(shape) == 3 and shape[2] == 3 and shape[0] > 0 and shape[1] > 0):
        raise ValueError(f"an image must be HxWx3, got shape {shape!r}")
    if dtype != "uint8":
        raise ValueError(f"an image must be uint8, got {dtype or type(image).__name__}")
    h, w = int(shape[0]), int(shape[1])
    raw = image.tobytes()
    if len(raw) != h * w * 3:
        raise ValueError("the image's bytes do not match its shape")
    rows = b"".join(b"\x00" + raw[y * w * 3:(y + 1) * w * 3] for y in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def messages(evidence: Evidence) -> list[dict[str, Any]]:
    """The chat request for one episode: the task, its success rule when the evidence states one, and every
    camera image as a PNG data URL, in role order. Raises ValueError for an image that cannot be encoded."""
    criteria = evidence.facts.get("success_criteria")
    text = f"Task: {evidence.task}."
    if isinstance(criteria, str) and criteria.strip():
        text += f" Success means: {criteria.strip()}."
    parts: list[dict[str, Any]] = [{"type": "text", "text": text + " Images, one per camera:"}]
    for role in sorted(evidence.images):
        data = base64.b64encode(png(evidence.images[role])).decode("ascii")
        parts.append({"type": "text", "text": f"camera {role}:"})
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}})
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": parts}]


def parse_reply(text: Any) -> Verdict:
    """The model's reply as a verdict. Only one JSON object with a known outcome, a confidence in [0, 1] and a
    reason counts; anything else is unknown, naming what was wrong."""
    if not isinstance(text, str) or not text.strip():
        return Verdict("unknown", "the model gave an empty reply", 0.0)
    body = text.strip()
    if body.startswith("```"):  # a fenced block: take what is inside the fence
        body = body.strip("`")
        body = body[4:] if body.lower().startswith("json") else body
        body = body.strip()
    try:
        got = json.loads(body)
    except ValueError:
        return Verdict("unknown", f"the model's reply is not one JSON object: {text[:80]!r}", 0.0)
    if not isinstance(got, dict):
        return Verdict("unknown", f"the model's reply is not one JSON object: {text[:80]!r}", 0.0)
    outcome, conf, reason = got.get("outcome"), got.get("confidence"), got.get("reason")
    if outcome not in OUTCOMES:
        return Verdict("unknown", f"the model's outcome is {outcome!r}, not one of {', '.join(OUTCOMES)}", 0.0)
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf) or not 0 <= conf <= 1:
        return Verdict("unknown", f"the model's confidence is {conf!r}, not a number from 0 to 1", 0.0)
    if not isinstance(reason, str) or not reason.strip():
        return Verdict("unknown", "the model gave no reason", 0.0)
    if outcome == "unknown":
        return Verdict("unknown", f"the model could not tell: {reason.strip()}", 0.0)
    return Verdict(outcome, f"the model says: {reason.strip()}", float(conf))


def _no_redirect_handler():
    import urllib.request

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        """Refuse every redirect: the request carries the key, and it goes to ``ENDPOINT`` or nowhere."""

        def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001 (urllib's signature)
            return None

    return NoRedirect


@register("judge", "vlm")
class VLMJudge(Judge):
    """Success or failure as a hosted vision-language model reads the end-of-episode images. Counts only once
    validated."""

    CAPABILITIES = frozenset({"confidence", "images"})
    KIND = "model"
    REQUIRES = (f"env:{KEY_ENV}",)
    BLOCKS = "the VLM judge (outcomes read from camera images by a hosted model)"

    def __init__(self, model: str = DEFAULT_MODEL, timeout_s: float = TIMEOUT_S):
        # no endpoint setting: the key only ever goes to OpenRouter, never to a host a judge record names
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"model must name a model, got {model!r}")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not 0 < timeout_s <= 600:
            raise ValueError(f"timeout_s must be a number in (0, 600], got {timeout_s!r}")
        self.model, self.timeout_s = model.strip(), float(timeout_s)

    def normalized_config(self) -> dict[str, Any]:
        """Its full parameter set, defaults filled in, the model name stripped and the timeout a float
        (``judge_validation.judge_digest``)."""
        return {"model": self.model, "timeout_s": self.timeout_s}

    def example_evidence(self) -> list[tuple[Evidence, str]]:
        # no images: answered without asking the model, so a conformance run spends nothing
        return [(Evidence("ep_0000000000000000", "ball_into_tray", {"in_tray": True}), "unknown")]

    def _ask(self, msgs: Sequence[Mapping[str, Any]]) -> str:
        """The model's reply text. Raises ``VLMUnavailable`` naming the failure; the key is never in it."""
        import urllib.error
        import urllib.request

        key = os.environ.get(KEY_ENV, "")
        if not key:
            raise VLMUnavailable(f"missing env {KEY_ENV}")
        body = json.dumps({"model": self.model, "messages": list(msgs), "temperature": 0}).encode()
        req = urllib.request.Request(ENDPOINT, data=body, method="POST", headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        opener = urllib.request.build_opener(_no_redirect_handler())  # a redirect would carry the key on
        try:
            with opener.open(req, timeout=self.timeout_s) as resp:
                got = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise VLMUnavailable(f"the model endpoint answered HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise VLMUnavailable(f"the model endpoint could not be reached: {type(e).__name__}") from None
        except ValueError:
            raise VLMUnavailable("the model endpoint's answer is not JSON") from None
        try:
            content = got["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise VLMUnavailable("the model endpoint's answer has no reply") from None
        if isinstance(content, list):  # some models answer in parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return content if isinstance(content, str) else ""

    def judge(self, evidence: Evidence) -> Verdict:
        if not evidence.images:
            return Verdict("unknown", "no camera images in the evidence", 0.0)
        try:
            msgs = messages(evidence)
        except ValueError as e:
            return Verdict("unknown", f"an image could not be sent: {e}", 0.0)
        try:
            reply = self._ask(msgs)
        except VLMUnavailable as e:
            return Verdict("unknown", f"no answer from the model: {e}", 0.0)
        return parse_reply(reply)


def _brightness_reply(msgs: Sequence[Mapping[str, Any]]) -> str:
    """The fake model: success when every image is bright on average, failure when any is dark. It reads one pixel
    statistic, not the scene: it stands in for a model so the prompt and the parsing are tested, nothing more."""
    means = []
    for part in msgs[-1]["content"]:
        if part.get("type") != "image_url":
            continue
        raw = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
        means.append(_png_mean(raw))
    if not means:
        return json.dumps({"outcome": "unknown", "confidence": 0.0, "reason": "no image"})
    ok = min(means) >= 128
    return json.dumps({"outcome": "success" if ok else "failure", "confidence": 0.9,
                       "reason": f"mean brightness {min(means):.0f}"})


def _png_mean(data: bytes) -> float:
    """Mean channel value of a PNG ``png`` wrote (8-bit RGB, filter 0, one IDAT)."""
    pos, idat, w, h = 8, b"", 0, 0
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos:pos + 4])
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            w, h = struct.unpack(">II", body[:8])
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    rows = zlib.decompress(idat)
    px = b"".join(rows[y * (w * 3 + 1) + 1:(y + 1) * (w * 3 + 1)] for y in range(h))
    return sum(px) / len(px) if px else 0.0


@register("judge", "fake_vlm")
class FakeVLMJudge(VLMJudge):
    """The VLM judge's prompt and parsing over an in-memory model that answers from image brightness. Tests only."""

    FAKE = True
    REQUIRES = ()
    BLOCKS = ""

    def __init__(self, reply: str | Callable[[Sequence[Mapping[str, Any]]], str] | None = None, **kw: Any):
        super().__init__(**kw)
        self._reply = reply
        self.asked: list[Sequence[Mapping[str, Any]]] = []

    def normalized_config(self) -> dict[str, Any]:
        """``VLMJudge``'s, and its canned reply: a reply function has no config to tell it by, so it is refused."""
        if callable(self._reply):
            raise ValueError("a reply function is not a config: it cannot be told apart from another")
        return {**super().normalized_config(), "reply": self._reply}

    def example_evidence(self) -> list[tuple[Evidence, str]]:
        import numpy as np

        bright = np.full((4, 4, 3), 200, dtype=np.uint8)
        dark = np.full((4, 4, 3), 20, dtype=np.uint8)
        return [(Evidence("ep_0000000000000000", "ball_into_tray", images={"cam_top": bright}), "success"),
                (Evidence("ep_0000000000000001", "ball_into_tray", images={"cam_top": dark}), "failure"),
                (Evidence("ep_0000000000000002", "ball_into_tray"), "unknown")]

    def _ask(self, msgs: Sequence[Mapping[str, Any]]) -> str:
        self.asked.append(msgs)
        if self._reply is None:
            return _brightness_reply(msgs)
        if callable(self._reply):
            return self._reply(msgs)
        return self._reply
