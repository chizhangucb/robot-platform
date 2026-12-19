"""One shared guard for every moto test: no inherited storage setting can point it at a real service."""

import contextlib
import os
from unittest import mock

PREFIXES = ("RPLAT_S3_", "RPLAT_BLOB", "R2_", "AWS_")  # covers AWS_PROFILE, AWS_CONFIG_FILE,
# AWS_SHARED_CREDENTIALS_FILE, AWS_ENDPOINT_URL* and AWS keys; the original environment is restored on exit


@contextlib.contextmanager
def offline_env(**extra: str):
    """Drop every inherited storage endpoint, bucket, profile and credential variable. ``extra`` is set after."""
    with mock.patch.dict(os.environ):
        for k in [k for k in os.environ if k.startswith(PREFIXES)]:
            del os.environ[k]
        os.environ.update(extra)
        yield
