"""ReSpeaker v2 LED feedback for Whispryn."""

import json
from pathlib import Path


class Ring:
    def __init__(self, mic):
        self.mic = mic
        self.last = None

        path = Path(__file__).with_name(
            "respeaker_led_layout.json"
        )
        self.layout = json.loads(path.read_text())

        for key in (
            "front",
            "front_right_to_right",
            "left_to_front_left",
        ):
            indexes = self.layout[key]
            if not indexes or any(
                type(i) is not int or not 0 <= i < 12
                for i in indexes
            ):
                raise ValueError(f"Invalid LED group: {key}")

        self.mic.ctrl_transfer(
            0x40, 0, 0x20, 0x1C, [8], timeout=1000
        )

    def show(self, state):
        blue = (0, 0, 30)
        green = (0, 90, 0)
        amber = (90, 35, 0)
        red = (100, 0, 0)

        if state == "IDLE":
            indexes = self.layout["front"]
            color = blue
        elif state == "ACTIVE":
            indexes = range(12)
            color = blue
        elif state == "RIGHT":
            indexes = (self.layout["front_right_to_right"] + self.layout["right_to_back_right"])
            color = green
        elif state == "LEFT":
            indexes = (self.layout["back_left_to_left"] + self.layout["left_to_front_left"])
            color = green
        elif state == "FRONT":
            indexes = self.layout["front"]
            color = green
        elif state == "BACK":
            indexes = self.layout["back"]
            color = amber
        elif state == "LIMIT":
            indexes = range(12)
            color = red
        else:
            raise ValueError(f"Unknown LED state: {state}")

        payload = bytearray(48)

        for led in indexes:
            payload[led * 4:led * 4 + 4] = bytes(
                (*color, 0)
            )

        if bytes(payload) != self.last:
            self.mic.ctrl_transfer(
                0x40, 0, 6, 0x1C,
                payload, timeout=1000
            )
            self.last = bytes(payload)

    def restore(self):
        self.mic.ctrl_transfer(
            0x40, 0, 0, 0x1C,
            [0], timeout=1000
        )
