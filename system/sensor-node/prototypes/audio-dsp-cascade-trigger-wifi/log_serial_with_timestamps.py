#!/usr/bin/env python3
import argparse
import datetime as dt
import sys

import serial


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Log serial output with wall-clock timestamps for later alignment with playback logs."
    )
    parser.add_argument("port", help="Serial port path, for example /dev/cu.usbmodem...")
    parser.add_argument("--baudrate", type=int, default=115200, help="Serial baudrate")
    parser.add_argument(
        "--timestamp-format",
        default="%Y-%m-%d %H:%M:%S.%f",
        help="strftime format for the wall-clock prefix",
    )
    args = parser.parse_args()

    interface = serial.Serial(baudrate=args.baudrate, timeout=1)
    interface.dtr = False
    interface.rts = False
    interface.port = args.port
    with interface as ser:
        buffer = bytearray()
        while True:
            chunk = ser.read(4096)
            if not chunk:
                continue

            buffer.extend(chunk)
            while True:
                newline_index = buffer.find(b"\n")
                if newline_index < 0:
                    break

                line = buffer[:newline_index]
                del buffer[: newline_index + 1]
                timestamp = dt.datetime.now().strftime(args.timestamp_format)
                text = line.decode("utf-8", errors="replace").rstrip("\r")
                print(f"{timestamp} {text}", flush=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        sys.exit(130)
