"""ReSpeaker raw-angle mapping: FRONT at 90 degrees."""


def graph_angle(raw):
    if not isinstance(raw, int) or not 0 <= raw < 360:
        raise ValueError(f"Invalid ReSpeaker DOA: {raw}")
    return (raw + 180) % 360


def classify_graph(angle):
    if not isinstance(angle, int) or not 0 <= angle < 360:
        raise ValueError(f"Invalid graph angle: {angle}")

    if 250 <= angle <= 290:
        return "FRONT"
    if 111 <= angle <= 249:
        return "RIGHT"
    if angle >= 291 or angle <= 69:
        return "LEFT"
    return "BACK"


def classify_raw(raw):
    return classify_graph(graph_angle(raw))
