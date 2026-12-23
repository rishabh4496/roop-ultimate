"""Offline mode (ROOP_OFFLINE=1 / --offline): refuse non-loopback network access.

shortcut: this is a CPython audit hook, so it covers Python sockets in processes
that run run.py. Native code (ffmpeg, git), a proxy on loopback and Windows
overlapped connects are not covered; use an OS firewall rule where that matters.
This machine's own host name is refused too: resolving it can reach DNS.
"""
import ipaddress
import os
import sys


def _local(host) -> bool:
    if isinstance(host, (bytes, bytearray)):
        host = bytes(host).decode("ascii", "replace")
    if host in (None, "", "localhost"):
        return True
    try:
        address = ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def _hook(event, args):
    if event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"):
        host = args[0]
    elif event == "socket.getnameinfo":
        host = args[0][0]
    elif event in ("socket.connect", "socket.sendto", "socket.sendmsg") and isinstance(args[1], tuple):
        host = args[1][0]
    else:
        return
    if not _local(host):
        raise PermissionError("offline mode: refused network access to %r" % (host,))


def install() -> bool:
    """Arm the guard when ROOP_OFFLINE=1. It cannot be removed for this process."""
    if os.environ.get("ROOP_OFFLINE") != "1":
        return False
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.addaudithook(_hook)
    return True
