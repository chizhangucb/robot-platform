"""The HTTP API. ``create_app`` builds it; routes are found in ``rplat/api/routes/``."""
from rplat.api.app import create_app

__all__ = ["create_app"]
