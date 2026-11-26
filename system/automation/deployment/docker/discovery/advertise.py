#!/usr/bin/env python3
"""Advertise the TLS receiver through DNS-SD on Linux host interfaces."""

from __future__ import annotations

import ipaddress
import os
import signal
import socket
import sys
import time
from pathlib import Path

import ifaddr
from zeroconf import IPVersion, ServiceInfo, Zeroconf

SERVICE_TYPE = "_cry-monitor._tcp.local."
SKIPPED_PREFIXES = ("lo", "docker", "veth", "br-")
stopping = False


def stop(_signum: int, _frame: object) -> None:
    global stopping
    stopping = True


def suitable_addresses(interface_override: str) -> list[bytes]:
    addresses: list[bytes] = []
    for adapter in ifaddr.get_adapters():
        if interface_override:
            if adapter.nice_name != interface_override and adapter.name != interface_override:
                continue
        elif adapter.nice_name.startswith(SKIPPED_PREFIXES) or adapter.name.startswith(SKIPPED_PREFIXES):
            continue

        for item in adapter.ips:
            if not isinstance(item.ip, str):
                continue
            address = ipaddress.ip_address(item.ip)
            if address.version != 4 or address.is_loopback or address.is_link_local or address.is_unspecified:
                continue
            addresses.append(address.packed)
    return sorted(set(addresses))


def wait_for_gateway(host: str, port: int) -> None:
    while not stopping:
        try:
            with socket.create_connection((host, port), timeout=1):
                return
        except OSError:
            time.sleep(1)


def main() -> int:
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    receiver_id = Path("/run/cry-monitor-secrets/receiver-id").read_text(encoding="utf-8").strip()
    port = int(os.environ.get("CRY_RECEIVER_PORT", "3333"))
    pairing_port = int(os.environ.get("CRY_PAIRING_PORT", "3334"))
    if not 0 < port <= 65535 or not 0 < pairing_port <= 65535 or port == pairing_port:
        raise ValueError("Receiver and pairing ports must be distinct valid TCP ports")
    interface_override = os.environ.get("CRY_MDNS_INTERFACE", "").strip()
    addresses = suitable_addresses(interface_override)
    bind_address = ipaddress.IPv4Address(os.environ.get("CRY_RECEIVER_BIND_ADDRESS", "0.0.0.0"))
    if not bind_address.is_unspecified:
        addresses = [address for address in addresses if address == bind_address.packed]
    if not addresses:
        print("No IPv4 LAN address matches the receiver bind address and mDNS interface", file=sys.stderr)
        return 1

    gateway_host = "127.0.0.1" if bind_address.is_unspecified else str(bind_address)
    wait_for_gateway(gateway_host, port)
    if stopping:
        return 0

    short_id = receiver_id.split("-", 1)[0]
    hostname = f"cry-monitor-{short_id}.local."
    service_name = f"Cry Monitor {short_id}.{SERVICE_TYPE}"
    info = ServiceInfo(
        SERVICE_TYPE,
        service_name,
        addresses=addresses,
        port=port,
        properties={
            "receiver_id": receiver_id,
            "security": "tls-psk-v1",
            "protocol": "cm1",
            "version": "1",
            "pairing_port": str(pairing_port),
        },
        server=hostname,
    )
    zeroconf = Zeroconf(ip_version=IPVersion.V4Only)
    try:
        zeroconf.register_service(info, allow_name_change=False)
        printable = ", ".join(socket.inet_ntoa(address) for address in addresses)
        print(f"Advertising {service_name} at {printable}:{port} receiver_id={receiver_id}", flush=True)
        while not stopping:
            time.sleep(0.5)
    finally:
        zeroconf.unregister_service(info)
        zeroconf.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
