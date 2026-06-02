#!/usr/bin/env python3
import argparse
import collections
import re
import sys
import threading
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import serial


AVG_PATTERN = re.compile(r"avg=(\d+)")
FREQ_PATTERN = re.compile(r"freq=(\d+)")
MAX_I2S_24BIT_AMPLITUDE = (1 << 23) - 1


def parse_metrics(line: str) -> tuple[Optional[int], Optional[float]]:
    avg_match = AVG_PATTERN.search(line)
    freq_match = FREQ_PATTERN.search(line)

    if avg_match or freq_match:
        avg_value = int(avg_match.group(1)) if avg_match else None
        freq_value = float(freq_match.group(1)) if freq_match else float("nan")
        if freq_value == 0:
            freq_value = float("nan")
        return avg_value, freq_value

    stripped = line.strip()
    if stripped.isdigit():
        return int(stripped), float("nan")

    return None, None


def serial_reader(
    port: str,
    baud: int,
    timeout: float,
    amplitude_values: collections.deque[int],
    frequency_values: collections.deque[float],
    stop_event: threading.Event,
) -> None:
    interface = serial.Serial(baudrate=baud, timeout=timeout)
    interface.dtr = False
    interface.rts = False
    interface.port = port
    with interface as ser:
        ser.reset_input_buffer()

        while not stop_event.is_set():
            raw_line = ser.readline()
            if not raw_line:
                continue

            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line:
                continue

            avg_value, freq_value = parse_metrics(line)
            if avg_value is None and freq_value is None:
                print(line)
                continue

            amplitude_values.append(avg_value if avg_value is not None else amplitude_values[-1])
            frequency_values.append(freq_value if freq_value is not None else float("nan"))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot live microphone amplitude and dominant frequency values coming from the ESP32 serial monitor."
    )
    parser.add_argument("--port", required=True, help="Serial port, for example /dev/tty.usbserial-0001")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument("--timeout", type=float, default=1.0, help="Serial read timeout in seconds")
    parser.add_argument("--samples", type=int, default=200, help="How many recent points to keep visible")
    parser.add_argument("--interval", type=int, default=50, help="Plot refresh interval in milliseconds")
    parser.add_argument(
        "--y-max",
        type=int,
        default=MAX_I2S_24BIT_AMPLITUDE,
        help="Fixed maximum Y value for the amplitude graph",
    )
    parser.add_argument("--freq-min", type=float, default=20.0, help="Fixed minimum Y value for the frequency graph")
    parser.add_argument("--freq-max", type=float, default=20000.0, help="Fixed maximum Y value for the frequency graph")
    args = parser.parse_args()

    amplitude_values: collections.deque[int] = collections.deque([0], maxlen=args.samples)
    frequency_values: collections.deque[float] = collections.deque([float("nan")], maxlen=args.samples)
    stop_event = threading.Event()

    reader = threading.Thread(
        target=serial_reader,
        args=(args.port, args.baud, args.timeout, amplitude_values, frequency_values, stop_event),
        daemon=True,
    )
    reader.start()

    x_values = list(range(args.samples))
    fig, (ax_amplitude, ax_frequency) = plt.subplots(1, 2, figsize=(14, 5))
    amplitude_line, = ax_amplitude.plot(x_values, [0] * args.samples, linewidth=2, color="#1f77b4")
    frequency_line, = ax_frequency.plot(
        x_values, [float("nan")] * args.samples, linewidth=2, color="#ff7f0e"
    )
    amplitude_text = ax_amplitude.text(
        0.02,
        0.95,
        "Current: 0",
        transform=ax_amplitude.transAxes,
        verticalalignment="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )
    frequency_text = ax_frequency.text(
        0.02,
        0.95,
        "Current: -- Hz",
        transform=ax_frequency.transAxes,
        verticalalignment="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )

    ax_amplitude.set_title("Average Amplitude")
    ax_amplitude.set_xlabel("Recent samples")
    ax_amplitude.set_ylabel("Amplitude")
    ax_amplitude.grid(True, alpha=0.3)
    ax_amplitude.set_xlim(0, args.samples - 1)
    ax_amplitude.set_ylim(0, args.y_max)

    ax_frequency.set_title("Dominant Frequency")
    ax_frequency.set_xlabel("Recent samples")
    ax_frequency.set_ylabel("Frequency (Hz)")
    ax_frequency.grid(True, alpha=0.3)
    ax_frequency.set_xlim(0, args.samples - 1)
    ax_frequency.set_ylim(args.freq_min, args.freq_max)

    def update(_frame: int):
        amplitude_data = [0] * args.samples
        recent_amplitudes = list(amplitude_values)
        amplitude_data[-len(recent_amplitudes):] = recent_amplitudes

        frequency_data = [float("nan")] * args.samples
        recent_frequencies = list(frequency_values)
        frequency_data[-len(recent_frequencies):] = recent_frequencies

        amplitude_line.set_ydata(amplitude_data)
        frequency_line.set_ydata(frequency_data)
        amplitude_text.set_text(f"Current: {recent_amplitudes[-1]}")

        latest_frequency = recent_frequencies[-1]
        if latest_frequency != latest_frequency:
            frequency_text.set_text("Current: -- Hz")
        else:
            frequency_text.set_text(f"Current: {latest_frequency:.0f} Hz")

        return amplitude_line, frequency_line, amplitude_text, frequency_text

    animation = FuncAnimation(fig, update, interval=args.interval, blit=True, cache_frame_data=False)
    fig._animation = animation
    fig.tight_layout()

    try:
        plt.show()
    finally:
        stop_event.set()
        reader.join(timeout=2.0)

    return 0


if __name__ == "__main__":
    sys.exit(main())
