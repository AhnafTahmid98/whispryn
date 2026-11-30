#!/usr/bin/env python3
"""Whispryn sound tracking. Dry-run unless --servo is supplied."""

import argparse
import collections
import fcntl
import json
import os
import statistics
import time
import urllib.request

import usb.core

from auto_clap_whistle_pan import (
    Pan, read_angle,
    CENTER, RIGHT_LIMIT, LEFT_LIMIT,
)
# LED control intentionally disabled.
# Keep the existing tracker logic unchanged.
class Ring:
    def __init__(self, mic):
        pass

    def show(self, state):
        pass

    def restore(self):
        pass

from whispryn_direction_map import classify_raw

URL = "http://127.0.0.1:8765/api/status"


# Faster physical PAN command ramp.
# This does not change the servo travel limits.
PAN_RATE_US_PER_SEC = 400.0
PAN_UPDATE_S = 0.02


def move_pan_smooth(pan, target):
    target = max(RIGHT_LIMIT, min(LEFT_LIMIT, target))

    while abs(target - pan.position) > 0.01:
        step = min(
            abs(target - pan.position),
            PAN_RATE_US_PER_SEC * PAN_UPDATE_S
        )

        if target < pan.position:
            step = -step

        pan.set_pulse(pan.position + step)
        time.sleep(PAN_UPDATE_S)



def fetch():
    with urllib.request.urlopen(URL, timeout=1.5) as r:
        state = json.load(r)

    if state.get("status") != "Listening" or state.get("error"):
        raise RuntimeError(
            f"Dashboard error: {state.get('error') or state.get('status')}"
        )
    return state


def signature(state):
    # Detect a new dashboard update, without retriggering
    # several times on an unchanged API response.
    return (
        state.get("rf_name"),
        round(float(state.get("rms", 0)), 8),
        tuple(round(float(x), 6) for x in state.get("rf", [])),
        tuple(round(float(x), 6) for x in state.get("yamnet", [])),
    )


def recent_doa(samples, now):
    """Recent, consistent direction; supports 359-to-0 wraparound."""
    values = [
        a for timestamp, a in samples
        if now - timestamp < 0.55
    ]
    if len(values) < 3:
        return None

    anchor = values[-1]
    offsets = [
        ((a - anchor + 180) % 360) - 180
        for a in values
    ]

    middle = statistics.median(offsets)
    inliers = [
        x for x in offsets
        if abs(x - middle) <= 16
    ]

    if len(inliers) < max(3, (len(values) + 1) // 2):
        return None

    return round(
        anchor + statistics.median(inliers)
    ) % 360


def correction(raw, deadband=0):
    """Choose small bounded PAN corrections toward raw 90 degrees."""
    zone = classify_raw(raw)

    if zone == "BACK":
        return zone, "HOLD_BACK", 0.0, 0

    error = ((raw - 90 + 180) % 360) - 180

    if abs(error) <= deadband:
        return zone, "ALIGNED", 0.0, error

    step = min(40.0, max(6.0, abs(error) * 3.0))
    direction = "LEFT" if error > 0 else "RIGHT"

    delta = step if error > 0 else -step

    return zone, direction, delta, error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--servo", action="store_true")
    parser.add_argument("--deadband", type=int, default=0)
    parser.add_argument("--rms-min", type=float, default=0.006)
    args = parser.parse_args()

    if not 0 <= args.deadband <= 20:
        parser.error("Deadband must be between 0 and 20")
    if not 0 <= args.rms_min <= 1:
        parser.error("Invalid RMS threshold")

    lock_fd = os.open(
        "/tmp/whispryn-auto-pan.lock",
        os.O_CREAT | os.O_RDWR, 0o600
    )

    try:
        fcntl.flock(
            lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB
        )
    except BlockingIOError:
        os.close(lock_fd)
        raise RuntimeError("Another PAN controller is running")

    pan = None
    leds = None

    try:
        mic = usb.core.find(
            idVendor=0x2886, idProduct=0x0018
        )

        if mic is None:
            raise RuntimeError("ReSpeaker not found")

        read_angle(mic)

        first = fetch()
        previous_signature = signature(first)
        previous_label = first.get("rf_name")
        previous_rms = float(first.get("rms", 0))
        last_sleep_seq = int(first.get("sleep_seq", 0))
        last_wake_seq = int(first.get("wake_seq", 0))

        noise_levels = collections.deque(
            [previous_rms] * 5, maxlen=15
        )
        rms_history = collections.deque(maxlen=12)

        if args.servo:
            print("REAL PAN MODE")
            print("Confirm PAN is physically centered.")
            confirmation = input(
                "Type CENTERED to enable: "
            )

            if confirmation != "CENTERED":
                print("Cancelled. Motor not enabled.")
                return

            pan = Pan()
            pan.set_pulse(CENTER)

        leds = Ring(mic)
        leds.show("IDLE")

        position = CENTER
        samples = collections.deque(maxlen=15)

        deadline = 0.0
        last_tracking = -100.0
        last_clap_burst = -100.0
        led_until = 0.0
        last_warning = -100.0

        print("\nWHISPRYN AIM-TO-90")
        print("MODE:", "REAL SERVO" if pan else "DRY RUN")
        print("TARGET: 90 degrees")
        print("HEY = TRACKING ON | SLEEP = TRACKING OFF")
        print("CLAP: new sound event")
        print("WHISTLE: repeated tracking corrections")
        print("Ctrl+C stops the program\n", flush=True)

        while True:
            now = time.monotonic()

            samples.append((now, read_angle(mic)))

            # Awake stays enabled until the SLEEP voice command.
            if deadline and now >= led_until:
                leds.show("ACTIVE")

            state = fetch()

            new_sleep_seq = int(state.get("sleep_seq", 0))

            if new_sleep_seq != last_sleep_seq:
                last_sleep_seq = new_sleep_seq
                last_wake_seq = int(state.get("wake_seq", last_wake_seq))
                deadline = 0.0

                if leds is not None:
                    leds.show("IDLE")

                print(
                    "SLEEP -> TRACKING OFF. "
                    "Say HEY to wake again.",
                    flush=True
                )

                previous_signature = signature(state)
                previous_label = state.get(
                    "rf_name", "background"
                )
                previous_rms = float(
                    state.get("rms", 0)
                )
                continue

            new_wake_seq = int(state.get("wake_seq", 0))

            if new_wake_seq != last_wake_seq:
                last_wake_seq = new_wake_seq

                if not deadline:
                    deadline = 1.0
                    print(
                        "VOICE HEY -> TRACKING ON",
                        flush=True
                    )

            current_signature = signature(state)

            if current_signature != previous_signature:
                previous_signature = current_signature

                label = state.get("rf_name", "background")
                rms = float(state.get("rms", 0))

                noise = statistics.median(noise_levels)

                rms_history.append((now, rms))

                recent_peak = max(
                    value
                    for timestamp, value in rms_history
                    if now - timestamp <= 0.75
                )

                threshold = max(
                    args.rms_min, noise * 1.4
                )

                rf_scores = state.get("rf", [])
                whistle_score = (
                    float(rf_scores[3])
                    if len(rf_scores) == 4 else 0.0
                )

                clap_score = (
                    float(rf_scores[1])
                    if len(rf_scores) == 4 else 0.0
                )

                if label == "whistle":
                    audible = (
                        whistle_score >= 0.55
                        and rms >= threshold
                    )
                elif label == "clap":
                    audible = (
                        clap_score >= 0.40
                        and rms >= threshold
                    )
                else:
                    audible = False

                if label != previous_label:
                    print(
                        f"MODEL={label} RMS={rms:.4f}",
                        flush=True
                    )

                if deadline and label in ("clap", "whistle"):
                    rising = label != previous_label

                    clap_burst = (
                        label == "clap"
                        and now - last_clap_burst >= 0.55
                        and rms >= max(
                            args.rms_min,
                            previous_rms * 1.65,
                            noise * 1.8
                        )
                    )

                    if clap_burst:
                        last_clap_burst = now

                    if label == "clap":
                        trigger = (
                            audible
                            and (rising or clap_burst)
                            and now - last_tracking >= 0.45
                        )
                    else:
                        trigger = (
                            audible
                            and now - last_tracking >= 0.60
                        )

                    if trigger:
                        raw = recent_doa(samples, now)
                        last_tracking = now
                        deadline = 1.0

                        if raw is None:
                            print(
                                f"{label.upper()}: direction not stable; HOLD",
                                flush=True
                            )
                        else:
                            zone, action, delta, error = correction(
                                raw, args.deadband
                            )

                            before = position

                            if delta:
                                target = max(
                                    RIGHT_LIMIT,
                                    min(LEFT_LIMIT, position + delta)
                                )

                                if abs(target - position) < 0.01:
                                    action = "PAN_LIMIT"
                                    leds.show("LIMIT")
                                else:
                                    if pan:
                                        move_pan_smooth(pan, target)

                                    position = target
                                    leds.show(
                                        "LEFT" if delta > 0 else "RIGHT"
                                    )
                            else:
                                leds.show(
                                    "BACK" if zone == "BACK" else "FRONT"
                                )

                            led_until = time.monotonic() + 1.0

                            print(
                                f"{label.upper()} | "
                                f"RAW={raw}° | "
                                f"ZONE={zone} | "
                                f"ERROR={error:+d}° | "
                                f"ACTION={action} | "
                                f"PWM_CHANGE={position - before:+.1f}us | "
                                f"PAN={before:.1f}->{position:.1f}us | "
                                f"FROM_CENTER={position - CENTER:+.1f}us | "
                                f"{'LIVE' if pan else 'SIMULATED'}",
                                flush=True
                            )

                    elif not audible and now - last_warning > 3:
                        score = (
                            clap_score if label == "clap"
                            else whistle_score
                        )
                        reason = (
                            "LOW_RMS" if rms < threshold
                            else "LOW_RF_SCORE"
                        )

                        print(
                            f"{label.upper()} ignored: {reason} | "
                            f"RF_SCORE={score:.3f} | "
                            f"RMS={rms:.4f} | "
                            f"RMS_MIN={threshold:.4f}",
                            flush=True
                        )
                        last_warning = now

                elif label == "background" and rms <= 0.004:
                    noise_levels.append(rms)

                previous_label = label
                previous_rms = rms

            time.sleep(0.10)

    finally:
        if pan is not None:
            try:
                pan.stop()
                print("PAN PWM disabled; TILT unchanged")
            except Exception as exc:
                print("PAN cleanup warning:", exc)

        if leds is not None:
            try:
                leds.restore()
            except Exception as exc:
                print("LED cleanup warning:", exc)

        os.close(lock_fd)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped with Ctrl+C")
    except Exception as exc:
        raise SystemExit(f"TRACKER STOPPED: {exc}")
