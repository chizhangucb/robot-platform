"""Shared test helpers (CHI-989).

Helpers live here, not in a ``conftest.py``: every test folder has its own conftest, and pytest loads them all
under the one module name ``conftest``, so ``from conftest import X`` picks up whichever folder loaded last.
``tests/`` is on ``sys.path`` (``tests/conftest.py`` is rootless), so import as ``from _helpers.<module> import X``.
Fixtures stay in each folder's conftest and import what they need from here.
"""
