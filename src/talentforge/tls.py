"""Use the operating system's certificate store, so HTTPS works behind TLS inspection."""

from __future__ import annotations

import truststore

_injected = False


def use_system_trust_store() -> None:
    """Make Python's ssl module use the OS certificate store. Safe to call more than once."""
    global _injected
    if not _injected:
        truststore.inject_into_ssl()
        _injected = True
