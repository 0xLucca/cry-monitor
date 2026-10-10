"""Durable one-use enrollment behind stunnel; no TLS implementation of our own."""

import contextlib
import fcntl
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import select
import signal
import sys
import tempfile
import time

STATE_DIR = Path("/run/cry-monitor-secrets")
ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def atomic_write(path, content, mode=0o600):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".pairing-")
    try:
        with os.fdopen(fd, "w") as stream:
            os.fchmod(stream.fileno(), mode)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(name).unlink(missing_ok=True)


@contextlib.contextmanager
def locked(directory):
    with (directory / ".pairing.lock").open("a") as lock:
        os.fchmod(lock.fileno(), 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def load(directory):
    state = json.loads((directory / "pairing.json").read_text())
    if state.get("version") != 1 or not isinstance(state.get("clients"), dict):
        raise ValueError("Invalid enrollment state")
    entries = list(state["clients"].items())
    if state["bootstrap"] is not None:
        entries.append((state["bootstrap"]["identity"], state["bootstrap"]["psk"]))
    for identity, key in entries:
        if not re.fullmatch(r"esp32-[0-9a-f]{16}", identity) or not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError("Invalid enrollment credential")
    return state


def sync(directory, state):
    # Empty PSK tables are rejected by stunnel. An undistributed random key keeps
    # an inactive endpoint closed without adding certificates or a public key.
    for name, entries in (("clients.psk", state["clients"]),
                          ("pairing.psk", {} if state["bootstrap"] is None else
                           {state["bootstrap"]["identity"]: state["bootstrap"]["psk"]})):
        content = "".join(f"{identity}:{key}\n" for identity, key in entries.items())
        atomic_write(directory / name, content or f"disabled:{secrets.token_hex(32)}\n", 0o400)


def save(directory, state):
    # The JSON commit is authoritative. Startup repairs derived PSK tables if a
    # crash occurs between this commit and the stunnel reload.
    atomic_write(directory / "pairing.json", json.dumps(state) + "\n")
    sync(directory, state)


def reload_gateway():
    os.kill(int(Path("/var/run/stunnel/stunnel.pid").read_text()), signal.SIGHUP)


def new_code(directory, reload=True):
    raw = secrets.token_bytes(16)
    value = int.from_bytes(raw, "big")
    code = "".join(ALPHABET[(value >> shift) & 31] for shift in range(125, -1, -5))
    code = "-".join(code[index:index + 4] for index in range(0, len(code), 4))
    prk = hmac.new(b"cry-monitor-v1", raw, hashlib.sha256).digest()
    key = hmac.new(prk, b"tls-psk\x01", hashlib.sha256).digest()
    identity = "esp32-" + hashlib.sha256(b"cry-monitor-id-v1" + key).hexdigest()[:16]
    with locked(directory):
        state = load(directory)
        state["bootstrap"] = {"identity": identity, "psk": key.hex()}
        atomic_write(directory / "pairing.code", code + "\n")
        save(directory, state)
        if reload:
            reload_gateway()
    return code


def enroll(directory, request, reload=True):
    if len(request) != 88:
        raise ValueError("Invalid enrollment length")
    proof, encoded_identity, key = request[:32], request[32:56], request[56:]
    identity = encoded_identity.rstrip(b"\0").decode("ascii")
    if not re.fullmatch(r"esp32-[0-9a-f]{16}", identity) or key == bytes(32):
        raise ValueError("Invalid device credential")
    with locked(directory):
        state = load(directory)
        bootstrap = state["bootstrap"]
        # Also rejects stale, already authenticated sessions after manual refresh.
        if bootstrap is None or not hmac.compare_digest(proof, bytes.fromhex(bootstrap["psk"])):
            raise ValueError("Enrollment code is no longer valid")
        if identity in state["clients"] or hmac.compare_digest(proof, key) or any(
            hmac.compare_digest(bytes.fromhex(existing), key) for existing in state["clients"].values()
        ):
            raise ValueError("Device credential must be independent and new")
        state["clients"][identity] = key.hex()
        state["bootstrap"] = None
        save(directory, state)
        if reload:
            reload_gateway()


def read_exact(length, deadline):
    data = bytearray()
    while len(data) < length:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([0], [], [], remaining)[0]:
            raise TimeoutError("Enrollment request timed out")
        chunk = os.read(0, length - len(data))
        if not chunk:
            raise EOFError("Incomplete enrollment request")
        data.extend(chunk)
    return bytes(data)


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else "serve"
    if command == "sync":
        with locked(STATE_DIR):
            sync(STATE_DIR, load(STATE_DIR))
    elif command == "new-code":
        print(new_code(STATE_DIR))  # Only an explicit administrator command prints it.
    elif command == "serve":
        deadline = time.monotonic() + 10
        try:
            magic = read_exact(4, deadline)
            if magic == b"CMP1":
                with locked(STATE_DIR):
                    if load(STATE_DIR)["bootstrap"] is None:
                        return
                response = b"CMO1"
            elif magic == b"CME1":
                enroll(STATE_DIR, read_exact(88, deadline))
                response = b"CMA1"
            else:
                return  # Bootstrap credentials can never reach audio ingestion.
            os.write(1, response)
        except (OSError, ValueError, EOFError):
            return  # Never log credential-bearing input or exception details.
    else:
        raise SystemExit("Unknown pairing command")


if __name__ == "__main__":
    main()
