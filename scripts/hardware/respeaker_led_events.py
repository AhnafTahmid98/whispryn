#!/usr/bin/env python3
"""Whispryn LED-only sound direction test. No servo movement."""

import collections
import json
import time
from pathlib import Path
from urllib.request import urlopen

import usb.core

STATUS_URL = "http://127.0.0.1:8765/api/status"

REFS = {"RIGHT": 44.5, "FRONT": 90.0, "LEFT": 130.0}
ZONE_DEG = 18.0
ACTIVE_S = 30.0
POLL_S = 0.2

BLUE = (0, 0, 30)
GREEN = (0, 90, 0)
AMBER = (90, 35, 0)


def direction_of(angle):
    matches = [
        name for name, ref in REFS.items()
        if abs((angle - ref + 180) % 360 - 180) <= ZONE_DEG
    ]
    return matches[0] if len(matches) == 1 else "UNCLEAR"


def stable_direction(samples):
    if len(samples) < 6:
        return "UNCLEAR"

    counts = collections.Counter(map(direction_of, samples))
    name, count = counts.most_common(1)[0]
    return name if name != "UNCLEAR" and count >= 4 else "UNCLEAR"


def get_status():
    with urlopen(STATUS_URL, timeout=2) as response:
        state = json.load(response)

    if state.get("status") != "Listening" or state.get("error"):
        raise RuntimeError(
            "Dashboard not listening: "
            + str(state.get("error") or state.get("status"))
        )
    return state.get("rf_name")


def get_angle(mic):
    data = mic.ctrl_transfer(
        0xC0, 0, 0xC0, 21, 8, timeout=1000
    )

    if len(data) != 8:
        raise RuntimeError("Incomplete direction reading")

    angle = int.from_bytes(data[:4], "little", signed=True)

    if not 0 <= angle <= 359:
        raise RuntimeError(f"Invalid direction: {angle}")

    return angle


class LEDs:
    def __init__(self, mic, layout):
        self.mic = mic
        self.layout = layout
        self.previous = None
        mic.ctrl_transfer(0x40, 0, 0x20, 0x1C, [8])

    def display(self, mode, direction=None):
        colors = [(0, 0, 0)] * 12

        if mode == "IDLE":
            indexes = self.layout["front"]
            color = BLUE

        elif mode == "ACTIVE":
            indexes = range(12)
            color = BLUE

        elif mode == "UNCLEAR":
            indexes = range(12)
            color = AMBER

        else:
            group = {
                "RIGHT": "front_right_to_right",
                "FRONT": "front",
                "LEFT": "left_to_front_left",
            }[direction]
            indexes = self.layout[group]
            color = GREEN

        for index in indexes:
            colors[index] = color

        payload = bytes(
            value
            for rgb in colors
            for value in (*rgb, 0)
        )

        if payload != self.previous:
            self.mic.ctrl_transfer(
                0x40, 0, 6, 0x1C, payload, timeout=1000
            )
            self.previous = payload

    def restore(self):
        self.mic.ctrl_transfer(
            0x40, 0, 0, 0x1C, [0], timeout=1000
        )


def main():
    path = Path(__file__).with_name(
        "respeaker_led_layout.json"
    )
    layout = json.loads(path.read_text())

    for key in ("front", "front_right_to_right",
                "left_to_front_left"):
        indexes = layout.get(key)
        if not indexes or not all(
            type(i) is int and 0 <= i < 12
            for i in indexes
        ):
            raise RuntimeError(f"Invalid LED layout: {key}")

    get_status()  # Ensure dashboard is running first.

    mic = usb.core.find(
        idVendor=0x2886, idProduct=0x0018
    )
    if mic is None:
        raise RuntimeError("ReSpeaker not found")

    leds = LEDs(mic, layout)
    deadline = None
    previous_label = None
    samples = collections.deque(maxlen=6)
    handled = False
    ready = False
    quiet_since = None
    event_start = None
    held_direction = None
    hold_until = 0

    print("LED TEST — no servo movement")
    print("Say HEY to activate for 30 seconds.")
    print("Press Ctrl+C to stop.", flush=True)

    try:
        while True:
            label = get_status()
            now = time.monotonic()

            if deadline is not None and now >= deadline:
                deadline = None
                ready = False
                handled = False
                samples.clear()
                print("IDLE: waiting for HEY", flush=True)

            if label == "hey" and previous_label != "hey":
                deadline = now + ACTIVE_S
                ready = False
                handled = False
                quiet_since = None
                samples.clear()
                held_direction = None
                print("HEY → ACTIVE for 30 seconds", flush=True)

            if deadline is not None:
                if label in ("clap", "whistle"):
                    quiet_since = None

                    if ready and not handled:
                        if event_start is None:
                            event_start = now

                        samples.append(get_angle(mic))
                        direction = stable_direction(samples)

                        if direction != "UNCLEAR" or (
                            now - event_start >= 3.0
                        ):
                            print(
                                f"{label.upper()} → {direction} "
                                f"| angles={list(samples)}",
                                flush=True
                            )

                            handled = True
                            ready = False
                            held_direction = direction
                            hold_until = now + 2.0

                            if direction in REFS:
                                deadline = now + ACTIVE_S

                else:
                    if quiet_since is None:
                        quiet_since = now

                    if now - quiet_since >= 0.8:
                        ready = True
                        handled = False
                        event_start = None
                        samples.clear()

            else:
                held_direction = None

            if deadline is None:
                leds.display("IDLE")

            elif held_direction and now < hold_until:
                mode = (
                    "UNCLEAR" if held_direction == "UNCLEAR"
                    else "DIRECTION"
                )
                leds.display(mode, held_direction)

            else:
                leds.display("ACTIVE")

            previous_label = label
            time.sleep(POLL_S)

    finally:
        leds.restore()
        print("LEDs restored to built-in trace mode.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped.")
    except Exception as exc:
        raise SystemExit(f"LED TEST STOPPED: {exc}")
