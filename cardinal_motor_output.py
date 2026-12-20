"""Public, body-relative motor commands from the resident's simulated circuit."""

import math


AXES = ("x", "y", "z")
DIRECTIONS = (("left", "right"), ("down", "up"), ("back", "forward"))
FOOTER = "\n\n-# Motor intent · "


def motor_output(step, x, y, z):
    # Unit ball: diagonal commands have the same maximum strength as axial ones.
    scale = max(1.0, math.hypot(x, y, z))
    return {
        "step": step,
        "frame": "body",
        "unit": "normalized drive",
        **{axis: round(value / scale, 5) for axis, value in zip(AXES, (x, y, z))},
    }


def checked_output(raw, step):
    if (
        type(step) is not int
        or not 0 < step < 2**53
        or not isinstance(raw, dict)
        or type(raw.get("step")) is not int
        or raw["step"] != step
        or raw.get("unit") != "normalized drive"
        or raw.get("frame") != "body"
    ):
        return None
    if not all(
        type(raw.get(axis)) in (float, int) and -1 <= raw[axis] <= 1 for axis in AXES
    ):
        return None
    if math.hypot(*(raw[axis] for axis in AXES)) > 1.00002:
        return None
    return {key: raw[key] for key in ("step", "frame", "unit", *AXES)}


def direction(output):
    index = max(range(3), key=lambda i: abs(output[AXES[i]]))
    value = output[AXES[index]]
    return (
        DIRECTIONS[index][int(value > 0)]
        if abs(value) >= 0.035
        else "no strong direction"
    )


def text_with_axes(content, trace):
    """Compact alternative for Discord rooms that cannot display the image."""
    content = content[:2000]
    trace = trace or {}
    motor = checked_output(trace.get("motor_output"), trace.get("neuro_step"))
    if not motor:
        return content
    values = "  ".join(f"{axis.upper()} {motor[axis]:+.3f}" for axis in AXES)
    footer = FOOTER + values + " · +right / up / forward"
    return content[: 2000 - len(footer)].rstrip() + footer


def speech_only(text):
    return text.partition(FOOTER)[0].partition("\n\nSignal graph\n")[0]
