"""Local model integrity checks; direct FaceEngine acquisition is disabled.

Local model bytes are freshly hashed against the pinned registry declaration;
mutable sidecar metadata is never trusted as a substitute.
"""
from __future__ import annotations

import hashlib
import ipaddress
import re
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlsplit

import requests

CHUNK_SIZE = 1024 * 1024


class DownloadError(RuntimeError):
    """Acquisition is unavailable or failed closed."""


class IntegrityError(DownloadError):
    """A file's size or SHA256 does not match its declaration."""


def sha256_file(path: Path, chunk_size: int = CHUNK_SIZE) -> str:
    """Hex SHA256 of a file, streamed."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path: Path, sha256: str | None, size: int | None = None,
                use_sidecar: bool = True) -> bool:
    """True when ``path`` exists and matches ``size`` and ``sha256``.

    A missing ``sha256`` never verifies: local or downloaded bytes must be
    pinned before they are trusted. ``use_sidecar`` is retained for caller
    compatibility; mutable cache metadata never substitutes for a fresh hash.
    """
    if not path.is_file():
        return False
    if size is not None and path.stat().st_size != size:
        return False
    if sha256 is None:
        return False
    expected = sha256.lower()
    actual = sha256_file(path)
    return actual == expected


def download_file(urls: Iterable[str], destination: Path, *, sha256: str | None,
                  size: int | None = None, show_progress: bool = True,
                  session: requests.Session | None = None,
                  retries: int = 4) -> Path:
    """Fail closed: FaceEngine has no admitted explicit-acquisition path.

    This compatibility entry point remains because downstream callers may
    import it. No arguments or injected session can enable network access.
    """
    destination = Path(destination)
    if sha256 is None or not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
        raise IntegrityError(f"a valid sha256 is required to download {destination.name}")
    if type(size) is not int or size <= 0:
        raise IntegrityError(f"a positive exact size is required to download {destination.name}")
    url_list = list(urls)
    if not url_list:
        raise DownloadError(f"no download URL declared for {destination.name}")
    for url in url_list:
        try:
            parsed = urlsplit(url)
            host = parsed.hostname
            if (parsed.scheme.lower() != "https" or not host or parsed.username is not None
                    or parsed.password is not None or parsed.fragment):
                raise ValueError
            if host.lower() == "localhost" or host.lower().endswith((".localhost", ".local", ".internal")):
                raise ValueError
            try:
                address = ipaddress.ip_address(host)
            except ValueError:
                address = None
            if address is not None and not address.is_global:
                raise ValueError
            parsed.port
        except (ValueError, TypeError, AttributeError):
            raise DownloadError("only credential-free public HTTPS URLs are accepted") from None
    raise DownloadError(
        f"direct FaceEngine model acquisition is disabled for {destination.name}; "
        "use the managed artifact-admission flow")
