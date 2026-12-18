"""Liveness: answers 200 with no login, so the host can tell the container is up, and says which build it runs.

``build`` is the git commit the deploy was made from: ``RPLAT_BUILD`` if the deploy sets it, else Railway's
``RAILWAY_GIT_COMMIT_SHA``. Only a commit id (7 to 40 hex digits) is shown; anything else, or nothing, is
``unknown``, never a guess. The repo is public, so a commit id tells a caller nothing the repo does not.
"""
import os
import re

from fastapi import APIRouter

PUBLIC = True
BUILD_VARS = ("RPLAT_BUILD", "RAILWAY_GIT_COMMIT_SHA")
router = APIRouter()


def build() -> str:
    for k in BUILD_VARS:
        v = (os.environ.get(k) or "").strip().lower()
        if v:
            return v if re.fullmatch(r"[0-9a-f]{7,40}", v) else "unknown"
    return "unknown"


@router.api_route("/health", methods=["GET", "HEAD"])
def health() -> dict[str, str]:
    return {"status": "ok", "build": build()}
