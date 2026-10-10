#!/usr/bin/env python3
"""Create persistent local credentials required by the Compose deployment."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import pairing

SECRET_DIR = Path("/state/secrets")
CRY_DATA_DIR = Path("/state/cry-data")
MOSQUITTO_DATA_DIR = Path("/state/mosquitto-data")

CROCKFORD_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
HKDF_SALT = b"cry-monitor-v1"
HKDF_INFO = b"tls-psk"
IDENTITY_PREFIX = b"cry-monitor-id-v1"


def atomic_write(path: Path, content: str, mode: int, uid: int = 0, gid: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        os.chown(temporary, uid, gid)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def crockford_encode(raw: bytes) -> str:
    value = int.from_bytes(raw, "big")
    encoded = "".join(
        CROCKFORD_ALPHABET[(value >> shift) & 0x1F]
        for shift in range(125, -1, -5)
    )
    return "-".join(encoded[index : index + 4] for index in range(0, len(encoded), 4))


def crockford_decode(code: str) -> bytes:
    normalized = "".join(character for character in code.upper() if character not in "- \t\r\n")
    if len(normalized) != 26 or normalized[0] not in CROCKFORD_ALPHABET[:8]:
        raise ValueError("Pairing code must encode exactly 128 bits")
    value = 0
    for character in normalized:
        try:
            digit = CROCKFORD_ALPHABET.index(character)
        except ValueError as error:
            raise ValueError(f"Invalid Crockford character: {character}") from error
        value = (value << 5) | digit
    return value.to_bytes(16, "big")


def hkdf_sha256(ikm: bytes, length: int = 32) -> bytes:
    prk = hmac.new(HKDF_SALT, ikm, hashlib.sha256).digest()
    output = b""
    block = b""
    counter = 1
    while len(output) < length:
        block = hmac.new(prk, block + HKDF_INFO + bytes([counter]), hashlib.sha256).digest()
        output += block
        counter += 1
    return output[:length]


def derive_pairing(raw: bytes) -> tuple[str, bytes]:
    psk = hkdf_sha256(raw)
    digest = hashlib.sha256(IDENTITY_PREFIX + psk).hexdigest()
    return f"esp32-{digest[:16]}", psk


def create_pairing() -> tuple[str, str, bytes]:
    raw = secrets.token_bytes(16)
    code = crockford_encode(raw)
    identity, psk = derive_pairing(raw)
    atomic_write(SECRET_DIR / "pairing.code", f"{code}\n", 0o600)
    atomic_write(SECRET_DIR / "clients.psk", f"{identity}:{psk.hex()}\n", 0o600)
    gateway = SECRET_DIR / "gateway"
    gateway.mkdir(mode=0o700, exist_ok=True)
    pairing.atomic_write(gateway / "pairing.code", code + "\n")
    pairing.save(gateway, {"version": 1, "bootstrap": {"identity": identity, "psk": psk.hex()}, "clients": {}})
    return code, identity, psk


def ensure_pairing() -> None:
    gateway = SECRET_DIR / "gateway"
    if (gateway / "pairing.json").exists():
        pairing.load(gateway)
        return  # Consumed codes stay consumed across initializer/container restarts.
    code_path = SECRET_DIR / "pairing.code"
    psk_path = SECRET_DIR / "clients.psk"
    if not code_path.is_file():
        if psk_path.exists():
            raise RuntimeError("Pairing code is missing; restore it without replacing the existing PSK")
        create_pairing()
        return

    code = code_path.read_text(encoding="utf-8").strip()
    identity, psk = derive_pairing(crockford_decode(code))
    expected_line = f"{identity}:{psk.hex()}\n"
    if psk_path.exists() and psk_path.read_text(encoding="utf-8") != expected_line:
        raise RuntimeError("Pairing files disagree; restore the matching files without rotating credentials")
    if not psk_path.is_file():
        atomic_write(psk_path, expected_line, 0o600)


def ensure_mqtt_credentials() -> None:
    username_files = {
        "receiver": SECRET_DIR / "receiver-mqtt.username",
        "homeassistant": SECRET_DIR / "homeassistant-mqtt.username",
    }
    password_files = {
        "receiver": SECRET_DIR / "receiver-mqtt.password",
        "homeassistant": SECRET_DIR / "homeassistant-mqtt.password",
    }
    password_database = SECRET_DIR / "mosquitto.passwd"

    complete = password_database.is_file() and all(path.is_file() for path in username_files.values()) and all(
        path.is_file() for path in password_files.values()
    )
    if complete:
        return
    if password_database.exists() or any(path.exists() for path in (*username_files.values(), *password_files.values())):
        raise RuntimeError("Incomplete MQTT credentials; restore the missing files without rotating existing secrets")

    credentials = {
        "receiver": ("cry_publisher", secrets.token_urlsafe(32)),
        "homeassistant": ("homeassistant", secrets.token_urlsafe(32)),
    }
    temporary_database = SECRET_DIR / ".mosquitto.passwd.tmp"
    temporary_database.unlink(missing_ok=True)
    for index, (role, (username, password)) in enumerate(credentials.items()):
        command = ["mosquitto_passwd", "-b"]
        if index == 0:
            command.append("-c")
        command.extend([str(temporary_database), username, password])
        subprocess.run(command, check=True)
        uid = 10001 if role == "receiver" else 0
        atomic_write(username_files[role], f"{username}\n", 0o400 if uid else 0o600, uid=uid, gid=uid)
        atomic_write(password_files[role], f"{password}\n", 0o400 if uid else 0o600, uid=uid, gid=uid)

    os.chmod(temporary_database, 0o600)
    os.chown(temporary_database, 1883, 1883)
    os.replace(temporary_database, password_database)


def ensure_directories() -> None:
    for path, uid in ((CRY_DATA_DIR, 10001), (MOSQUITTO_DATA_DIR, 1883)):
        path.mkdir(parents=True, exist_ok=True)
        os.chown(path, uid, uid)
    os.chmod(CRY_DATA_DIR, 0o700)
    os.chmod(MOSQUITTO_DATA_DIR, 0o750)


def ensure_service_secrets() -> None:
    gateway = SECRET_DIR / "gateway"
    gateway.mkdir(exist_ok=True)
    os.chmod(gateway, 0o700)
    with pairing.locked(gateway):
        if not (gateway / "pairing.json").exists():
            # Existing ESP credentials remain permanent; never rotate their keys.
            clients = dict(line.split(":", 1) for line in read_secret("clients.psk").splitlines())
            pairing.save(gateway, {"version": 1, "bootstrap": None, "clients": clients})
        else:
            pairing.sync(gateway, pairing.load(gateway))
    # Preserve the canonical files and expose only each service's required copies.
    for service, names, uid in (
        ("receiver", ("receiver-mqtt.username", "receiver-mqtt.password"), 10001),
        ("broker", ("mosquitto.passwd",), 1883),
        ("discovery", ("receiver-id",), 10002),
    ):
        directory = SECRET_DIR / service
        directory.mkdir(exist_ok=True)
        os.chmod(directory, 0o711)
        for name in names:
            atomic_write(directory / name, (SECRET_DIR / name).read_text(), 0o400, uid, uid)


def ensure() -> None:
    SECRET_DIR.mkdir(parents=True, exist_ok=True)
    # Services use separate numeric UIDs. Allow traversal of the shared mount
    # while relying on each secret file's owner and restrictive mode for access.
    os.chmod(SECRET_DIR, 0o711)
    ensure_directories()

    receiver_id_path = SECRET_DIR / "receiver-id"
    if not receiver_id_path.is_file():
        if (SECRET_DIR / "clients.psk").exists() or (SECRET_DIR / "pairing.code").exists():
            raise RuntimeError("Receiver ID is missing; restore it without changing the existing pairing")
        atomic_write(receiver_id_path, f"{uuid.uuid4()}\n", 0o644)

    ensure_pairing()

    ensure_mqtt_credentials()
    ensure_service_secrets()
    print_summary()


def read_secret(name: str) -> str:
    return (SECRET_DIR / name).read_text(encoding="utf-8").strip()


def print_summary() -> None:
    state = pairing.load(SECRET_DIR / "gateway")
    print("Cry Monitor initialization complete.")
    print(f"Receiver ID: {read_secret('receiver-id')}")
    print(f"Registered ESP32 credentials: {len(state['clients'])}")
    print(f"Enrollment code active: {state['bootstrap'] is not None}")
    print(f"Home Assistant MQTT username: {read_secret('homeassistant-mqtt.username')}")
    print("Secrets were reused when already present; container restarts do not rotate them.")
    print("Read gateway/pairing.code for initial enrollment; issue a new code explicitly for another enrollment.")
    print("Read homeassistant-mqtt.password locally when configuring Home Assistant.")


def main() -> int:
    command = sys.argv[1] if len(sys.argv) > 1 else "ensure"
    if command == "ensure":
        controllers = Path("/sys/fs/cgroup/cgroup.controllers")
        if controllers.is_file() and "memory" not in controllers.read_text().split():
            raise SystemExit("Memory cgroup is disabled; enable it on the host before starting this stack")
        ensure()
        return 0
    if command == "rotate-pairing":
        raise SystemExit("Pairing rotation requires a reviewed migration that preserves ESP32 NVS")
    raise SystemExit(f"Unknown command: {command}")


if __name__ == "__main__":
    raise SystemExit(main())
