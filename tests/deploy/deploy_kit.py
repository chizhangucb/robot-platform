"""Shared by the deploy tests: deploy/compose.yaml read as data, its embedded scripts, and fresh secrets."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy"
COMPOSE = DEPLOY / "compose.yaml"
#: every secret file deploy/secrets/ must hold (one compose secret each, at /run/secrets/<name>); nothing else is a secret
SECRETS = ("postgres_password", "garage_rpc_secret", "s3_access_key_id", "s3_secret_access_key")


def compose() -> dict[str, Any]:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def script(name: str) -> str:
    """A ``configs`` entry's content as the container sees it (compose turns ``$$`` into ``$``)."""
    return compose()["configs"][name]["content"].replace("$$", "$")


def fresh_secrets() -> dict[str, str]:
    """Secrets the way deploy/README.md makes them (openssl rand -hex), by file name."""
    return {
        "postgres_password": secrets.token_hex(24),
        "garage_rpc_secret": secrets.token_hex(32),
        "s3_access_key_id": "GK" + secrets.token_hex(12),
        "s3_secret_access_key": secrets.token_hex(32),
    }


def write_secrets(folder: Path, values: dict[str, str]) -> Path:
    """One file per secret, one line each, mode 0400, in a 0700 folder: what the README's steps make."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, value in values.items():
        f = folder / name
        if f.exists():
            f.chmod(0o600)
        f.write_text(value + "\n", encoding="utf-8")
        f.chmod(0o400)
    return folder


def write_env(path: Path, values: dict[str, str]) -> Path:
    path.write_text("".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8")
    path.chmod(0o600)
    return path


def interpolate(value: str, env: dict[str, str]) -> str:
    """Compose's ``${VAR:?msg}`` and ``${VAR:-default}`` for one string, enough to read the services' env."""
    import re

    def sub(m: re.Match) -> str:
        name, op, arg = m.group(1), m.group(2), m.group(3)
        v = env.get(name, "")
        if op == ":?" and not v:
            raise KeyError(f"{name}: {arg}")
        return v if v or op != ":-" else arg

    return re.sub(r"\$\{([A-Z0-9_]+)(:\?|:-)?([^}]*)\}", sub, value)


def service_env(service: str, env: dict[str, str]) -> dict[str, str]:
    raw = compose()["services"][service].get("environment") or {}
    return {k: interpolate(str(v), env) for k, v in raw.items()}
