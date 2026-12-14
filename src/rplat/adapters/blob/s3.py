"""Blob store on any S3-compatible service: Cloudflare R2, Backblaze B2, AWS S3, MinIO."""
from __future__ import annotations

import contextlib
import os
import secrets
from pathlib import Path
from typing import Any, Iterator

from rplat.slots import BlobStore, check_key, register

_MISSING = ("404", "NoSuchKey", "NotFound")


@register("blob", "s3")
class S3BlobStore(BlobStore):
    """Any S3-compatible bucket. For R2 the endpoint is https://<account>.r2.cloudflarestorage.com."""

    REQUIRES = ("env:RPLAT_S3_BUCKET",)
    BLOCKS = "cloud file storage and sync"

    def __init__(self, bucket: str | None = None, endpoint_url: str | None = None, prefix: str = "",
                 region: str | None = None, client: Any = None):
        self.bucket = bucket or os.environ["RPLAT_S3_BUCKET"]
        if prefix:
            check_key(prefix.rstrip("/"))
            prefix = prefix.rstrip("/") + "/"
        self.prefix = prefix
        if client is None:
            import boto3

            client = boto3.client(
                "s3", endpoint_url=endpoint_url or os.environ.get("RPLAT_S3_ENDPOINT"),
                region_name=region or os.environ.get("RPLAT_S3_REGION", "auto"),
                aws_access_key_id=os.environ.get("RPLAT_S3_ACCESS_KEY_ID"),
                aws_secret_access_key=os.environ.get("RPLAT_S3_SECRET_ACCESS_KEY"))
        self.s3 = client

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["S3BlobStore"]:
        """The configured bucket, under a fresh ``conformance-test/<random>/`` prefix that is emptied after."""
        store = cls(prefix=f"conformance-test/{secrets.token_hex(6)}")
        try:
            yield store
        finally:
            store.delete_all_under_prefix()

    def _k(self, key: str) -> str:
        return f"{self.prefix}{check_key(key)}"

    @staticmethod
    def _missing(e: Exception) -> bool:
        code = str(getattr(e, "response", {}).get("Error", {}).get("Code", ""))
        return code in _MISSING

    def put(self, key: str, data: bytes) -> None:
        self.s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=bytes(data))

    def get(self, key: str) -> bytes:
        k = self._k(key)
        try:
            return self.s3.get_object(Bucket=self.bucket, Key=k)["Body"].read()
        except Exception as e:
            if self._missing(e):
                raise KeyError(key) from None
            raise

    def exists(self, key: str) -> bool:
        """True or False only when the service says so; any other failure raises, never reads as absent."""
        k = self._k(key)
        try:
            self.s3.head_object(Bucket=self.bucket, Key=k)
            return True
        except Exception as e:
            if self._missing(e):
                return False
            raise

    def list(self, prefix: str = "") -> list[str]:
        out: list[str] = []
        pag = self.s3.get_paginator("list_objects_v2")
        for page in pag.paginate(Bucket=self.bucket, Prefix=f"{self.prefix}{prefix}"):
            for o in page.get("Contents", []):
                out.append(o["Key"][len(self.prefix):])
        return sorted(out)

    def delete(self, key: str) -> None:
        self.s3.delete_object(Bucket=self.bucket, Key=self._k(key))

    def delete_all_under_prefix(self) -> int:
        """Remove every key under this store's prefix. Refuses when there is no prefix (the whole bucket)."""
        if not self.prefix:
            raise ValueError("refusing to empty a whole bucket: this store has no prefix")
        n = 0
        for key in self.list():
            self.s3.delete_object(Bucket=self.bucket, Key=f"{self.prefix}{key}")
            n += 1
        return n
