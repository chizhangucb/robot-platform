"""Blob store on any S3-compatible service: Cloudflare R2, Backblaze B2, AWS S3, MinIO."""
from __future__ import annotations

import contextlib
import os
import secrets
from pathlib import Path
from typing import Any, Iterator

from rplat.secretfile import env_secret
from rplat.slots import BlobStore, check_key, register

_MISSING = ("404", "NoSuchKey", "NotFound")
_ADDRESSING = ("path", "virtual", "auto")
_CHECKSUM = ("when_required", "when_supported")
#: Defaults per service. B2 and R2 reject the CRC32 trailer newer boto3 sends unless asked, so they use
#: ``when_required``. B2 needs a real region ("us-west-004") taken from its endpoint; R2 uses "auto".
PROVIDERS: dict[str, dict[str, str]] = {
    "aws": {},
    "r2": {"region": "auto", "checksum": "when_required"},
    "b2": {"checksum": "when_required", "signature_version": "s3v4", "addressing_style": "path"},
    "minio": {"addressing_style": "path", "region": "us-east-1"},
}


def b2_region(endpoint_url: str) -> str | None:
    """``us-west-004`` from ``https://s3.us-west-004.backblazeb2.com``, else None."""
    host = endpoint_url.split("://", 1)[-1].split("/", 1)[0]
    parts = host.split(".")
    return parts[1] if len(parts) >= 4 and parts[0] == "s3" and parts[-2:] == ["backblazeb2", "com"] else None


def _opt(value: str | None, env: str, default: str | None, allowed: tuple[str, ...] | None = None) -> str | None:
    v = value or os.environ.get(env) or default
    if v is not None and allowed is not None and v not in allowed:
        raise ValueError(f"bad {env} value {v!r}: use one of {', '.join(allowed)}")
    return v
EXPIRE_PREFIXES = ("tmp", "conformance-test")  # scratch space the bucket clears itself
EXPIRE_DAYS = 1


@register("blob", "s3")
class S3BlobStore(BlobStore):
    """Any S3-compatible bucket. For R2 the endpoint is https://<account>.r2.cloudflarestorage.com; for Backblaze B2
    it is https://s3.<region>.backblazeb2.com (set ``provider="b2"`` or RPLAT_S3_PROVIDER=b2).

    Options (argument, else env, else the provider default): ``provider`` (aws, r2, b2, minio), ``addressing_style``
    (path, virtual, auto), ``signature_version`` (s3v4), ``checksum`` (when_required, when_supported).
    Credentials: ``RPLAT_S3_ACCESS_KEY_ID`` and ``RPLAT_S3_SECRET_ACCESS_KEY``, or each read from the file its
    ``*_FILE`` variable names (``rplat.secretfile``)."""

    REQUIRES = ("env:RPLAT_S3_BUCKET",)
    BLOCKS = "cloud file storage and sync"
    REMOTE = True

    def __init__(self, bucket: str | None = None, endpoint_url: str | None = None, prefix: str = "",
                 region: str | None = None, client: Any = None, provider: str | None = None,
                 addressing_style: str | None = None, signature_version: str | None = None,
                 checksum: str | None = None):
        self.bucket = bucket or os.environ["RPLAT_S3_BUCKET"]
        if prefix:
            check_key(prefix.rstrip("/"))
            prefix = prefix.rstrip("/") + "/"
        self.prefix = prefix
        if client is None:
            import boto3
            from botocore.config import Config

            provider = _opt(provider, "RPLAT_S3_PROVIDER", "aws", tuple(PROVIDERS))
            d = PROVIDERS[provider]
            endpoint = endpoint_url or os.environ.get("RPLAT_S3_ENDPOINT")
            region = region or os.environ.get("RPLAT_S3_REGION") or (b2_region(endpoint or "") if provider == "b2"
                                                                     else None) or d.get("region", "auto")
            cfg: dict[str, Any] = {}
            style = _opt(addressing_style, "RPLAT_S3_ADDRESSING_STYLE", d.get("addressing_style"), _ADDRESSING)
            if style:
                cfg["s3"] = {"addressing_style": style}
            sig = _opt(signature_version, "RPLAT_S3_SIGNATURE_VERSION", d.get("signature_version"))
            if sig:
                cfg["signature_version"] = sig
            chk = _opt(checksum, "RPLAT_S3_CHECKSUM", d.get("checksum"), _CHECKSUM)
            if chk:
                cfg["request_checksum_calculation"] = chk
                cfg["response_checksum_validation"] = chk
            client = boto3.client(
                "s3", endpoint_url=endpoint, region_name=region, config=Config(**cfg),
                aws_access_key_id=env_secret("RPLAT_S3_ACCESS_KEY_ID"),
                aws_secret_access_key=env_secret("RPLAT_S3_SECRET_ACCESS_KEY"))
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

    def store_id(self) -> str:
        endpoint = getattr(getattr(self.s3, "meta", None), "endpoint_url", "") or ""
        return f"s3:{endpoint}/{self.bucket}/{self.prefix}"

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

    def sizes(self, prefix: str = "") -> dict[str, int]:
        """Key -> size from one bucket listing (no object is read)."""
        out: dict[str, int] = {}
        pag = self.s3.get_paginator("list_objects_v2")
        for page in pag.paginate(Bucket=self.bucket, Prefix=f"{self.prefix}{prefix}"):
            for o in page.get("Contents", []):
                out[o["Key"][len(self.prefix):]] = int(o["Size"])
        return dict(sorted(out.items()))

    def list(self, prefix: str = "") -> list[str]:
        return sorted(self.sizes(prefix))

    def delete(self, key: str) -> None:
        self.s3.delete_object(Bucket=self.bucket, Key=self._k(key))

    def lifecycle_rules(self) -> list[dict[str, Any]]:
        """Rules that expire scratch space after a day: ``tmp/`` and the conformance-test prefixes."""
        return [{"ID": f"rplat-expire-{name}", "Status": "Enabled",
                 "Filter": {"Prefix": f"{self.prefix}{name}/"}, "Expiration": {"Days": EXPIRE_DAYS}}
                for name in EXPIRE_PREFIXES]

    def get_lifecycle(self) -> list[dict[str, Any]]:
        """The bucket's lifecycle rules as the service reports them (empty when there are none)."""
        try:
            return list(self.s3.get_bucket_lifecycle_configuration(Bucket=self.bucket).get("Rules", []))
        except Exception as e:
            if str(getattr(e, "response", {}).get("Error", {}).get("Code", "")) in ("NoSuchLifecycleConfiguration",):
                return []
            raise

    def apply_lifecycle(self) -> list[dict[str, Any]]:
        """Set the scratch-expiry rules, keeping any other rule already on the bucket. Returns the rules read back."""
        ours = self.lifecycle_rules()
        ids = {r["ID"] for r in ours}
        keep = [r for r in self.get_lifecycle() if r.get("ID") not in ids]
        self.s3.put_bucket_lifecycle_configuration(Bucket=self.bucket,
                                                   LifecycleConfiguration={"Rules": keep + ours})
        return self.get_lifecycle()

    def delete_all_under_prefix(self) -> int:
        """Remove every key under this store's prefix. Refuses when there is no prefix (the whole bucket)."""
        if not self.prefix:
            raise ValueError("refusing to empty a whole bucket: this store has no prefix")
        n = 0
        for key in self.list():
            self.s3.delete_object(Bucket=self.bucket, Key=f"{self.prefix}{key}")
            n += 1
        return n
