"""Blob store adapters: local directory (default, offline) and S3-compatible
(Cloudflare R2, Backblaze B2, AWS S3, MinIO)."""
from __future__ import annotations

import os
from pathlib import Path

from rplat.slots import BlobStore, register


@register("blob", "local")
class LocalBlobStore(BlobStore):
    def __init__(self, root: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, key: str) -> Path:
        if ".." in Path(key).parts or key.startswith("/"):
            raise ValueError(f"bad key {key!r}")
        return self.root / key

    def put(self, key: str, data: bytes) -> None:
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)

    def get(self, key: str) -> bytes:
        return self._p(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._p(key).exists()

    def list(self, prefix: str = "") -> list[str]:
        out = []
        for p in self.root.rglob("*"):
            if p.is_file() and not p.name.endswith(".tmp"):
                k = p.relative_to(self.root).as_posix()
                if k.startswith(prefix):
                    out.append(k)
        return sorted(out)

    def delete(self, key: str) -> None:
        self._p(key).unlink(missing_ok=True)

    def path(self, key: str) -> str:
        return str(self._p(key))


@register("blob", "s3")
class S3BlobStore(BlobStore):
    """Any S3-compatible store. For R2: endpoint https://<acct>.r2.cloudflarestorage.com."""
    REQUIRES = ["env:RPLAT_S3_BUCKET"]

    def __init__(self, bucket: str | None = None, endpoint_url: str | None = None,
                 prefix: str = "", region: str | None = None, client=None):
        import boto3
        self.bucket = bucket or os.environ["RPLAT_S3_BUCKET"]
        self.prefix = prefix
        self.s3 = client or boto3.client(
            "s3", endpoint_url=endpoint_url or os.environ.get("RPLAT_S3_ENDPOINT"),
            region_name=region or os.environ.get("RPLAT_S3_REGION", "auto"))

    def _k(self, key: str) -> str:
        return f"{self.prefix}{key}"

    def put(self, key: str, data: bytes) -> None:
        self.s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=data)

    def get(self, key: str) -> bytes:
        return self.s3.get_object(Bucket=self.bucket, Key=self._k(key))["Body"].read()

    def exists(self, key: str) -> bool:
        try:
            self.s3.head_object(Bucket=self.bucket, Key=self._k(key))
            return True
        except Exception:
            return False

    def list(self, prefix: str = "") -> list[str]:
        out: list[str] = []
        pag = self.s3.get_paginator("list_objects_v2")
        for page in pag.paginate(Bucket=self.bucket, Prefix=self._k(prefix)):
            for o in page.get("Contents", []):
                out.append(o["Key"][len(self.prefix):])
        return sorted(out)

    def delete(self, key: str) -> None:
        self.s3.delete_object(Bucket=self.bucket, Key=self._k(key))
