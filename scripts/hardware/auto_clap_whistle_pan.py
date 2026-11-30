#!/usr/bin/env python3
"""WHISPRYN: real-hardware autonomous clap/whistle PAN tracking."""

import collections
import fcntl
import json
import os
import time
import urllib.request

import usb.core
from respeaker_leds import Ring
from whispryn_direction_map import graph_angle, classify_raw

# Existing Whispryn dashboard
URL = "http://127.0.0.1:8765/api/status"

# Calibrated PAN values (microseconds)
CENTER = 1866.44
RIGHT_LIMIT = 871.0
LEFT_LIMIT = 2506.0
STEP_US = 40.0

# Direction calibration is in whispryn_direction_map.py
COOLDOWN_S = 2.0
ACTIVE_WINDOW_S = 30.0
I2C_SLAVE = 0x0703


def side_of(raw_angle):
    return classify_raw(raw_angle)


def direction_decision(angles):
    """Four of six readings must agree before moving."""
    if len(angles) < 6:
        return None

    counts = collections.Counter(
        side_of(a) for a in angles
    )
    direction, count = counts.most_common(1)[0]
    return direction if count >= 4 else None


class Pan:
    """Control PCA9685 PAN channel 0 without changing TILT."""

    def __init__(self):
        self.fd = os.open("/dev/i2c-1", os.O_RDWR)

        try:
            fcntl.ioctl(self.fd, I2C_SLAVE, 0x40)

            os.write(self.fd, bytes([0xFE]))
            prescale = os.read(self.fd, 1)[0]

            if prescale == 0x1E:
                print(
                    "PCA9685 reset detected: configuring 50 Hz",
                    flush=True
                )

                # Do not change global frequency while
                # any channel is actively outputting PWM.
                for channel in range(16):
                    reg = 0x09 + 4 * channel
                    os.write(self.fd, bytes([reg]))
                    off_high = os.read(self.fd, 1)[0]

                    if not (off_high & 0x10):
                        raise RuntimeError(
                            f"Channel {channel} is not FULL_OFF. "
                            "Refusing global frequency change."
                        )

                os.write(self.fd, bytes([0x00]))
                mode = os.read(self.fd, 1)[0]

                if mode & 0x40:
                    raise RuntimeError(
                        "External oscillator selected; "
                        "automatic initialization refused"
                    )

                # Enter sleep before updating PRE_SCALE.
                sleep_mode = (mode & 0x7F) | 0x10
                os.write(
                    self.fd, bytes([0x00, sleep_mode])
                )
                time.sleep(0.01)

                os.write(
                    self.fd, bytes([0xFE, 0x79])
                )

                # Wake oscillator and restart PWM logic.
                awake_mode = sleep_mode & ~0x10
                os.write(
                    self.fd, bytes([0x00, awake_mode])
                )
                time.sleep(0.01)

                os.write(
                    self.fd, bytes([0x00, awake_mode | 0x80])
                )

                os.write(self.fd, bytes([0xFE]))
                prescale = os.read(self.fd, 1)[0]

            if prescale != 0x79:
                raise RuntimeError(
                    f"PCA9685 initialization failed: {prescale:#x}"
                )

            print(
                "PCA9685 READY: 50 Hz",
                flush=True
            )
        except BaseException:
            os.close(self.fd)
            raise

        self.position = CENTER

    def write_reg(self, reg, value):
        os.write(self.fd, bytes([reg, value]))

    def set_pulse(self, pulse):
        if not RIGHT_LIMIT <= pulse <= LEFT_LIMIT:
            raise ValueError(f"PAN outside limits: {pulse}")

        ticks = round(pulse * 4096 * 50 / 1_000_000)

        # PCA9685 channel 0 only.
        # This clears FULL_OFF and enables a positioning pulse.
        for reg, value in (
            (0x06, 0),
            (0x07, 0),
            (0x08, ticks & 255),
            (0x09, (ticks >> 8) & 15),
        ):
            self.write_reg(reg, value)

        self.position = pulse

    def stop(self):
        try:
            # FULL_OFF for PAN only.
            self.write_reg(0x09, 0x10)
        finally:
            os.close(self.fd)


def move_pan_smooth(pan, target):
    """Ramp PWM commands at a bounded rate."""
    RATE_US_PER_SEC = 180.0
    UPDATE_S = 0.02
    target = max(RIGHT_LIMIT, min(LEFT_LIMIT, target))

    while abs(target - pan.position) > 0.01:
        change = min(
            abs(target - pan.position),
            RATE_US_PER_SEC * UPDATE_S,
        )
        if target < pan.position:
            change = -change
        pan.set_pulse(pan.position + change)
        time.sleep(UPDATE_S)


def model_label():
    """Read the existing trained Random Forest model."""
    with urllib.request.urlopen(URL, timeout=1.5) as response:
        state = json.load(response)

    if state.get("status") != "Listening" or state.get("error"):
        raise RuntimeError(
            "Dashboard not listening: "
            + str(state.get("error") or state.get("status"))
        )

    return state.get("rf_name")


def read_angle(mic):
    data = mic.ctrl_transfer(
        0xC0, 0, 0xC0, 21, 8, timeout=1000
    )

    if len(data) != 8:
        raise RuntimeError("Incomplete ReSpeaker response")

    angle = int.from_bytes(data[:4], "little", signed=True)

    if not 0 <= angle <= 359:
        raise RuntimeError(f"Invalid microphone angle: {angle}")

    return angle


def main():
    # Prevent a second instance of this program.
    lock_fd = os.open(
        "/tmp/whispryn-auto-pan.lock",
        os.O_CREAT | os.O_RDWR,
        0o600,
    )
    try:
        fcntl.flock(
            lock_fd,
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError:
        os.close(lock_fd)
        raise RuntimeError("Auto-PAN controller already running")

    try:
        label = model_label()
        if label not in ("background", "clap", "hey", "whistle"):
            raise RuntimeError("Random Forest is not ready")

        mic = usb.core.find(
            idVendor=0x2886,
            idProduct=0x0018,
        )

        if mic is None:
            raise RuntimeError("ReSpeaker not found")

        read_angle(mic)

        pan = Pan()
        leds = None
        try:
            leds = Ring(mic)
            print("WHISPRYN AUTONOMOUS PAN", flush=True)
            print("REAL HARDWARE OUTPUT ENABLED", flush=True)
            print("Starting PAN at 1866.44 us", flush=True)
            print("TILT will not be commanded", flush=True)

            confirmation = input("Confirm PAN is physically at its calibrated center. ""Type CENTERED to enable: "
            )
            if confirmation != "CENTERED":
                raise RuntimeError("PAN startup cancelled")
            pan.set_pulse(CENTER)

            angles = collections.deque(maxlen=6)
            last_event = -1e9

            # One HEY starts a 30-second active session.
            active_deadline = None
            armed = False
            quiet_since = None
            previous_label = None
            led_hold_until = 0.0
            print("IDLE: waiting for 'hey'", flush=True)

            while True:
                angle = read_angle(mic)
                label = model_label()
                now = time.monotonic()

                if active_deadline is not None and now >= active_deadline:
                    active_deadline = None
                    armed = False
                    quiet_since = None
                    angles.clear()
                    print("IDLE: 30 seconds without an accepted sound", flush=True)

                # Only a new HEY wakes or refreshes the session.
                if label == "hey" and previous_label != "hey":
                    active_deadline = now + ACTIVE_WINDOW_S
                    armed = False
                    quiet_since = None
                    angles.clear()
                    print("WAKE: ACTIVE for 30 seconds", flush=True)

                elif active_deadline is not None:
                    if label not in ("clap", "whistle"):
                        angles.clear()
                        if quiet_since is None:
                            quiet_since = now
                        elif now - quiet_since >= 1.0:
                            armed = True
                    else:
                        quiet_since = None
                        if armed:
                            angles.append(angle)

                        if (
                            armed
                            and now - last_event >= COOLDOWN_S
                            and len(angles) == 6
                        ):
                            direction = direction_decision(angles)

                            print(
                                f"\nSOUND: {label.upper()} | "
                                f"RAW: {list(angles)} | "
                                f"GRAPH: {[graph_angle(a) for a in angles]} | "
                                f"SIDES: {[side_of(a) for a in angles]} | "
                                f"DECISION: {direction or 'NO_CONSENSUS'}",
                                flush=True,
                            )
                            before = pan.position

                            if direction == "RIGHT":
                                requested = before - STEP_US
                            elif direction == "LEFT":
                                requested = before + STEP_US
                            else:
                                requested = before

                            target = max(RIGHT_LIMIT, min(LEFT_LIMIT, requested))

                            if direction == "RIGHT" and before <= RIGHT_LIMIT + 0.01:
                                action = "OUT_OF_PAN_RANGE: RIGHT"
                            elif direction == "LEFT" and before >= LEFT_LIMIT - 0.01:
                                action = "OUT_OF_PAN_RANGE: LEFT"
                            elif target != before:
                                move_pan_smooth(pan, target)
                                action = f"MOVING {direction}"
                            else:
                                action = f"HOLD: {direction or 'NO_CONSENSUS'}"

                            if action.startswith("OUT_OF_PAN_RANGE"):
                                led_state = "LIMIT"
                            elif direction is None:
                                led_state = "ACTIVE"
                            else:
                                led_state = direction
                            leds.show(led_state)
                            led_hold_until = time.monotonic() + 1.5

                            print(
                                f"{label.upper()} | MIC {angle}° | {action} | "
                                f"PAN {before:.2f} -> {target:.2f} us",
                                flush=True,
                            )

                            # Restart inactivity timer only for an accepted direction.
                            if direction in ("RIGHT", "LEFT", "FRONT", "BACK"):
                                active_deadline = time.monotonic() + ACTIVE_WINDOW_S

                            last_event = time.monotonic()
                            armed = False
                            angles.clear()
                else:
                    angles.clear()

                if label != previous_label:
                    print(f"Model: {label}", flush=True)
                    previous_label = label

                if active_deadline is None:
                    leds.show("IDLE")
                elif time.monotonic() >= led_hold_until:
                    leds.show("ACTIVE")

                time.sleep(0.15)

        finally:
            try:
                pan.stop()
            finally:
                if leds is not None:
                    leds.restore()
            print(
                "PAN PWM OFF. TILT unchanged.",
                flush=True,
            )

    finally:
        os.close(lock_fd)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped by operator.")
    except Exception as exc:
        raise SystemExit(f"AUTO-PAN STOPPED: {exc}")
