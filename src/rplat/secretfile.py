"""Secrets read from files (``NAME_FILE``), so a value never sits in a process's environment or a container's config.

A ``NAME_FILE`` variable names a file holding the value of ``NAME``, the way Docker's ``/run/secrets`` and the
official images' ``*_FILE`` settings work. The file is read raw (no ``$`` or quote handling): one line, with at most
one trailing line break, which is dropped. Anything else is refused with the variable's name, never the value.
"""
from __future__ import annotations

import os
from pathlib import Path


class SecretFileError(ValueError):
    """A secret file that is missing, unreadable, empty or not one line. Names the variable, never the value."""


def read_secret_file(path: str | Path, what: str) -> str:
    """The one-line value in ``path``. ``what`` names it in errors (the ``*_FILE`` variable)."""
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        raise SecretFileError(f"{what}: no file at {path}") from None
    except IsADirectoryError:
        raise SecretFileError(f"{what}: {path} is a folder, not a file") from None
    except PermissionError:
        raise SecretFileError(f"{what}: cannot read {path} (permission denied)") from None
    except OSError as e:
        raise SecretFileError(f"{what}: cannot read {path} ({type(e).__name__})") from None
    if raw.endswith(b"\n"):
        raw = raw[:-1]
    if not raw:
        raise SecretFileError(f"{what}: {path} is empty")
    if any(c in raw for c in b"\n\r\0"):
        raise SecretFileError(f"{what}: {path} must hold one line (a line break, carriage return or NUL inside)")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise SecretFileError(f"{what}: {path} is not UTF-8 text") from None


def env_secret(name: str) -> str | None:
    """``NAME``'s value from ``NAME_FILE`` when that is set, else ``NAME`` itself, else None.

    Both set is refused: two sources for one secret is ambiguous. ``NAME_FILE`` set but empty is refused too."""
    file_var = f"{name}_FILE"
    if file_var in os.environ:
        if os.environ.get(name):
            raise SecretFileError(f"both {name} and {file_var} are set; give only one")
        if not os.environ[file_var]:
            raise SecretFileError(f"{file_var} is set but empty")
        return read_secret_file(os.environ[file_var], file_var)
    return os.environ.get(name)
