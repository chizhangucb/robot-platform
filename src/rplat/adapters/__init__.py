"""Adapters: one subpackage per slot. The only place a vendor SDK may be imported (tests/rules).

Each public module in ``rplat.adapters.<slot>`` is imported by discovery and registers its classes with
``@register``. Import vendor SDKs inside methods, never at the top of a module, so discovery stays fast and
an adapter whose package is missing is listed as unavailable instead of breaking the scan.
"""
