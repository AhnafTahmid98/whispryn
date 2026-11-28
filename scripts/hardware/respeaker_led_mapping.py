import time
import usb.core

mic = usb.core.find(idVendor=0x2886, idProduct=0x0018)

if mic is None:
    raise SystemExit("ReSpeaker not found")

try:
    mic.ctrl_transfer(0x40, 0, 0x20, 0x1C, [8])

    print("WHISPRYN LED MAPPING")
    print("Press Enter for the next LED.")
    print("Record which LED is FRONT, RIGHT, BACK, and LEFT.")

    for led in range(12):
        colors = bytearray(48)
        colors[led * 4:led * 4 + 4] = [0, 100, 0, 0]

        mic.ctrl_transfer(0x40, 0, 6, 0x1C, colors)

        print(f"\nLED {led} is GREEN", flush=True)
        input("Note its position, then press Enter...")

finally:
    mic.ctrl_transfer(0x40, 0, 0, 0x1C, [0])

print("\nLED mapping complete")
