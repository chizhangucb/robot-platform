"""Shared by the deploy tests: deploy/compose.yaml read as data, its embedded scripts, and fresh secrets."""
from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy"
COMPOSE = DEPLOY / "compose.yaml"
#: every secret deploy/.env must give, and nothing else is a secret
SECRETS = ("POSTGRES_PASSWORD", "GARAGE_RPC_SECRET", "GARAGE_ACCESS_KEY_ID", "GARAGE_SECRET_ACCESS_KEY")


def compose() -> dict[str, Any]:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def script(name: str) -> str:
    """A ``configs`` entry's content as the container sees it (compose turns ``$$`` into ``$``)."""
    return compose()["configs"][name]["content"].replace("$$", "$")


def fresh_secrets() -> dict[str, str]:
    """Secrets the way deploy/README.md makes them (openssl rand -hex)."""
    return {"POSTGRES_PASSWORD": secrets.token_hex(24), "GARAGE_RPC_SECRET": secrets.token_hex(32),
            "GARAGE_ACCESS_KEY_ID": "GK" + secrets.token_hex(12), "GARAGE_SECRET_ACCESS_KEY": secrets.token_hex(32)}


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
