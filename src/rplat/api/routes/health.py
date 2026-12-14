"""Liveness: answers 200 with no login, so the host can tell the container is up."""
from fastapi import APIRouter

PUBLIC = True
router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
