#!/usr/bin/env python3
"""Flash the Cry Monitor ESP32-S3 without resetting the serial control lines."""

import argparse
import hashlib
import struct
import time
import zlib
from pathlib import Path

import esptool
import serial


SECTOR_SIZE = 0x1000
PARTITION_TABLE = 0x8000
OTA_DATA = 0xE000
OTA_DATA_SIZE = 2 * SECTOR_SIZE
APP = 0x20000
APP_SIZE = 0x600000
FLASH_SIZE = 0x1000000
BUILD_DIR = Path(__file__).resolve().parents[1] / ".pio/build/esp32-s3-devkitc-1"


def digest(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def verify_partition_image(partitions: bytes) -> None:
    entry = struct.Struct("<HBBII16sI")
    if not partitions or len(partitions) > SECTOR_SIZE or len(partitions) % entry.size:
        raise ValueError("Expected the ESP32-S3 partition table in one flash sector.")

    expected_app = (0, 0x10, APP, APP_SIZE, b"ota_0", 0)
    app_found = False
    for magic, kind, subtype, address, size, label, flags in entry.iter_unpack(partitions):
        if magic != 0x50AA:
            break
        if (kind, subtype, address, size, label.rstrip(b"\0"), flags) == expected_app:
            app_found = True
        elif address < APP + APP_SIZE and address + size > APP:
            raise ValueError("The application write would overlap another partition.")
    if not app_found:
        raise ValueError("The partition table lacks the expected Cry Monitor application slot.")


def uses_default_app_slot(ota_data: bytes) -> bool:
    # With no factory partition, ESP-IDF records a valid sequence of 1 on first boot.
    initial = b"\xff" * OTA_DATA_SIZE
    sequence = struct.pack("<I", 1)
    default_entry = struct.pack("<I20sII", 1, b"\xff" * 20, 2, zlib.crc32(sequence, 0xFFFFFFFF))
    return ota_data in (initial, default_entry.ljust(OTA_DATA_SIZE, b"\xff"))


def flash(port_name: str, build_dir: Path, wait_seconds: int) -> None:
    bootloader_path = build_dir / "bootloader.bin"
    partitions_path = build_dir / "partitions.bin"
    app_path = build_dir / "firmware.bin"
    bootloader = bootloader_path.read_bytes()
    partitions = partitions_path.read_bytes()
    app = app_path.read_bytes()
    if not bootloader.startswith(b"\xe9") or len(bootloader) > PARTITION_TABLE:
        raise ValueError("Expected the ESP32-S3 bootloader before the partition table.")
    verify_partition_image(partitions)
    if not app.startswith(b"\xe9") or len(app) > APP_SIZE:
        raise ValueError("Expected an ESP32-S3 application that fits the Cry Monitor partition.")

    port = serial.Serial(port=None, baudrate=115200, timeout=1, exclusive=True)
    port.dtr = False
    port.rts = False
    port.port = port_name
    with port:
        if wait_seconds:
            print("Hold BOOT, tap EN/RESET, then release BOOT now.", flush=True)
            deadline = time.monotonic() + wait_seconds
            recent = b""
            while time.monotonic() < deadline:
                recent = (recent + port.read(port.in_waiting or 1))[-256:]
                if b"waiting for download" in recent:
                    break
            else:
                raise ValueError("The ESP32 did not report download mode before the timeout.")
        chip = esptool.detect_chip(port=port, connect_mode="no_reset", connect_attempts=1)
        if chip.CHIP_NAME != "ESP32-S3" or chip.secure_download_mode:
            raise ValueError("This uploader requires an ESP32-S3 in standard download mode.")
        if chip.get_secure_boot_enabled() or chip.get_flash_encryption_enabled():
            raise ValueError("This uploader requires an ESP32-S3 with unencrypted flash and secure boot off.")

        # The RAM flasher attaches the SPI flash before its capacity is queried.
        chip = chip.run_stub()
        if esptool.detect_flash_size(chip) != "16MB":
            raise ValueError("The Cry Monitor production partition layout requires 16 MB of flash.")

        current_table = chip.read_flash(PARTITION_TABLE, SECTOR_SIZE)
        images = [(APP, app_path)]
        if current_table == b"\xff" * SECTOR_SIZE:
            if chip.flash_md5sum(0, FLASH_SIZE) != digest(b"\xff" * FLASH_SIZE):
                raise ValueError("The partition table is missing and the flash contains data.")
            images = [(0, bootloader_path), (PARTITION_TABLE, partitions_path), *images]
            protected_start = PARTITION_TABLE + SECTOR_SIZE
            print("Blank flash verified. Installing the bootloader, partition table, and application.")
        elif current_table == partitions.ljust(SECTOR_SIZE, b"\xff"):
            if not uses_default_app_slot(chip.read_flash(OTA_DATA, OTA_DATA_SIZE)):
                raise ValueError("The board has OTA selection data. Inspect the active slot before upgrading.")
            protected_start = 0
            print("Cry Monitor partition table verified. Updating only the application.")
        else:
            raise ValueError("The device partition table differs from the Cry Monitor build.")

        protected_length = APP - protected_start
        protected_before = chip.flash_md5sum(protected_start, protected_length)
        if chip.flash_md5sum(APP, len(app)) != digest(app) or len(images) > 1:
            chip.sync()
            flash_arguments = [
                "--chip", "esp32s3", "--port", port_name, "--baud", "460800",
                "--before", "no_reset", "--after", "no_reset_stub", "write_flash",
                "--flash_mode", "keep", "--flash_freq", "keep", "--flash_size", "keep",
            ]
            for address, image_path in images:
                flash_arguments.extend([hex(address), str(image_path)])
            esptool.main(flash_arguments, esp=chip)
        if chip.flash_md5sum(APP, len(app)) != digest(app):
            raise ValueError("The application checksum on the device differs from the build.")
        if chip.flash_md5sum(protected_start, protected_length) != protected_before:
            raise ValueError("The protected flash region changed.")
        print("Application verified. Wi-Fi, pairing, and TLS storage passed the unchanged check.")
        # Use the chip's internal watchdog for reboot. The serial lines stay inactive.
        chip.watchdog_reset()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Serial port for a board in manual download mode")
    parser.add_argument("--build-dir", type=Path, default=BUILD_DIR, help="PlatformIO build output directory")
    parser.add_argument("--wait-for-download", type=int, default=0,
                        help="Seconds to wait for manual bootloader entry after opening the port")
    args = parser.parse_args()
    if args.wait_for_download < 0:
        parser.error("--wait-for-download must be nonnegative")
    try:
        flash(args.port, args.build_dir.resolve(), args.wait_for_download)
    except (esptool.FatalError, OSError, ValueError) as error:
        parser.exit(1, f"Upload stopped. {error}\n")


if __name__ == "__main__":
    main()
