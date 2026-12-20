"""SSRF guard for job URLs: only public http(s) addresses may be fetched.

A job link is user input, so without this the server could be made to fetch
http://169.254.169.254/ (cloud metadata), http://localhost:8000/ or other internal hosts.
Every redirect hop is checked too. (A DNS answer can still change between the check and the
fetch; for this demo the check is enough.)
"""

import asyncio
import ipaddress
import socket
from urllib.parse import urlsplit


class UnsafeUrlError(ValueError):
    pass


async def resolve(host: str) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos]


def is_public(ip: str) -> bool:
    addr = ipaddress.ip_address(ip.split("%")[0])
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return addr.is_global and not addr.is_multicast


async def check_url(url: str) -> None:
    """Raise UnsafeUrlError unless `url` is http(s) and every address it resolves to is public."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise UnsafeUrlError("only http(s) links are allowed")
    try:
        addresses = await resolve(parts.hostname)
    except OSError as exc:
        raise UnsafeUrlError(f"cannot resolve {parts.hostname}") from exc
    if not addresses or not all(is_public(ip) for ip in addresses):
        raise UnsafeUrlError("that link points to a private or local network address")
