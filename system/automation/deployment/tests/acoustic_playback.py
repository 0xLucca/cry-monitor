#!/usr/bin/env python3
"""Play a PCM16 WAV on one macOS device without changing the default output."""

import argparse
from array import array
import ctypes as C
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import wave

import sounddevice as sd


class Address(C.Structure):
    _fields_ = [("selector", C.c_uint32), ("scope", C.c_uint32), ("element", C.c_uint32)]


class CoreAudio:
    def __init__(self):
        self.ca = C.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        self.cf = C.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        self.cf.CFStringGetCString.argtypes = [C.c_void_p, C.c_void_p, C.c_long, C.c_uint32]
        self.cf.CFRelease.argtypes = [C.c_void_p]

    @staticmethod
    def address(selector, scope="glob"):
        return Address(int.from_bytes(selector.encode(), "big"), int.from_bytes(scope.encode(), "big"), 0)

    def get(self, device, selector, typ=C.c_uint32, scope="glob"):
        address = self.address(selector, scope)
        value = typ()
        size = C.c_uint32(C.sizeof(value))
        result = self.ca.AudioObjectGetPropertyData(device, C.byref(address), 0, None, C.byref(size), C.byref(value))
        if result:
            raise RuntimeError(f"CoreAudio read {selector} failed with {result}")
        return value.value

    def set(self, device, selector, value, scope="outp"):
        address = self.address(selector, scope)
        result = self.ca.AudioObjectSetPropertyData(device, C.byref(address), 0, None, C.sizeof(value), C.byref(value))
        if result:
            raise RuntimeError(f"CoreAudio write {selector} failed with {result}")

    def device(self, name):
        address = self.address("dev#")
        size = C.c_uint32()
        result = self.ca.AudioObjectGetPropertyDataSize(1, C.byref(address), 0, None, C.byref(size))
        if result:
            raise RuntimeError(f"CoreAudio enumeration failed with {result}")
        devices = (C.c_uint32 * (size.value // 4))()
        result = self.ca.AudioObjectGetPropertyData(1, C.byref(address), 0, None, C.byref(size), devices)
        if result:
            raise RuntimeError(f"CoreAudio enumeration failed with {result}")
        matches = []
        for device in devices:
            reference = self.get(device, "lnam", C.c_void_p)
            buffer = C.create_string_buffer(1024)
            try:
                self.cf.CFStringGetCString(reference, buffer, len(buffer), 0x08000100)
                if buffer.value.decode() == name:
                    matches.append(device)
            finally:
                self.cf.CFRelease(reference)
        if len(matches) != 1:
            raise RuntimeError(f"Expected one CoreAudio device named {name!r}, found {len(matches)}")
        return matches[0]


def utc():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--device", required=True, help="Exact output name from python -m sounddevice")
    parser.add_argument("--speaker-volume", type=float, default=0.55, help="Temporary device volume, 0 to 0.75")
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "darwin" or sys.byteorder != "little":
        parser.error("This playback helper requires a little-endian macOS host")
    if not 0 < args.speaker_volume <= 0.75 or not 0 < args.gain <= 3:
        parser.error("Use a speaker volume in (0, 0.75] and gain in (0, 3]")
    matches = [d for d in sd.query_devices() if d["name"] == args.device and d["max_output_channels"] > 0]
    if len(matches) != 1:
        parser.error("The output device must match exactly one available output")
    device = matches[0]
    with wave.open(str(args.audio), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
            parser.error("Provide an uncompressed PCM16 WAV")
        rate, channels, frames = wav.getframerate(), wav.getnchannels(), wav.getnframes()
        pcm = array("h", wav.readframes(frames))
    clipped = sum(abs(sample * args.gain) > 32767 for sample in pcm)
    pcm = array("h", (max(-32768, min(32767, round(sample * args.gain))) for sample in pcm))
    sd.check_output_settings(device=device["index"], channels=channels, dtype="int16", samplerate=rate)
    ca = CoreAudio()
    speaker = ca.device(args.device)
    defaults = {name: ca.get(1, name) for name in ("dOut", "sOut")}
    volume = ca.get(speaker, "volm", C.c_float, "outp")
    muted = ca.get(speaker, "mute", C.c_uint32, "outp")
    record = {
        "audio": str(args.audio.resolve()), "sha256": hashlib.sha256(args.audio.read_bytes()).hexdigest(),
        "device": args.device, "device_index": device["index"], "coreaudio_device_id": speaker,
        "duration_s": frames / rate, "gain": args.gain, "clipped_samples": clipped,
        "speaker_volume": args.speaker_volume, "original_speaker_volume": volume,
        "original_speaker_muted": muted, "defaults_before": defaults,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        ca.set(speaker, "volm", C.c_float(args.speaker_volume))
        ca.set(speaker, "mute", C.c_uint32(0))
        with sd.RawOutputStream(device=device["index"], samplerate=rate, channels=channels,
                                dtype="int16", latency="high") as stream:
            record["start_utc"] = utc()
            print(json.dumps({"playback_started": record}), flush=True)
            record["underflowed"] = stream.write(pcm.tobytes())
        record["end_utc"] = utc()
        record["completed"] = True
    finally:
        try:
            ca.set(speaker, "volm", C.c_float(volume))
        finally:
            ca.set(speaker, "mute", C.c_uint32(muted))
        record["defaults_after"] = {name: ca.get(1, name) for name in defaults}
        record["default_output_unchanged"] = record["defaults_after"] == defaults
        record["restored_speaker_volume"] = ca.get(speaker, "volm", C.c_float, "outp")
        record["restored_speaker_muted"] = ca.get(speaker, "mute", C.c_uint32, "outp")
        with args.output.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")
        print(json.dumps({"playback_finished": record}), flush=True)
    if not record["default_output_unchanged"]:
        raise RuntimeError("The default output changed during playback")


if __name__ == "__main__":
    main()
