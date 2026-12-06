"""Find doors and windows in a site photo with Claude's vision.

Claude replaces the old Roboflow model ("real-structure-v2"). For each opening
it returns the four corners of the opening in pixels, which measurements.py
turns into real sizes.

The API key is read from the environment (or a local .env file) or from
Streamlit secrets when deployed. It is never printed or logged.
"""

import base64
import math
import os
from typing import List, Literal

import cv2
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

# Models are config: change these to trade cost for accuracy.
DETECT_MODEL = "claude-opus-5-5"
DETECT_EFFORT = "medium"

# Claude 4.7+ processes images up to 2576 px on the long edge and 4784 visual
# tokens. We resize to exactly that size ourselves so the pixel coordinates
# Claude returns line up with the image we sent.
MAX_EDGE = 2576
MAX_VISUAL_TOKENS = 4784


def get_secret(name):
    """Return a secret from the environment, falling back to Streamlit secrets."""
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st

        return st.secrets.get(name)
    except Exception:
        return None


def resized_size(width, height, max_edge=MAX_EDGE, max_tokens=MAX_VISUAL_TOKENS):
    """The size Claude would resize an image to (largest size that fits both limits)."""

    def fits(w, h):
        return (
            math.ceil(w / 28) * 28 <= max_edge
            and math.ceil(h / 28) * 28 <= max_edge
            and math.ceil(w / 28) * math.ceil(h / 28) <= max_tokens
        )

    if fits(width, height):
        return width, height
    if height > width:
        h, w = resized_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def encode_for_claude(image_bgr):
    """Resize to the size Claude uses and JPEG-encode. Returns (base64, scale)."""
    h, w = image_bgr.shape[:2]
    new_w, new_h = resized_size(w, h)
    scale = new_w / w
    if (new_w, new_h) != (w, h):
        image_bgr = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Could not encode the image")
    return base64.standard_b64encode(buf.tobytes()).decode("utf-8"), scale, (new_w, new_h)


# ---------------------------------------------------------------------------
# What we ask Claude for
# ---------------------------------------------------------------------------
class Point(BaseModel):
    x: int = Field(description="Pixels from the left edge of the image")
    y: int = Field(description="Pixels from the top edge of the image")


class Opening(BaseModel):
    kind: Literal["door", "window", "garage door", "rough opening", "other opening"]
    description: str = Field(
        description="Short, specific name a builder would use, e.g. "
        "'front entry door', 'double-hung window left of sink', 'framed rough opening'"
    )
    top_left: Point
    top_right: Point
    bottom_right: Point
    bottom_left: Point
    on_marker_wall: bool = Field(
        description="True if this opening is on the same flat wall as the printed "
        "marker sheet. False if it is on a different wall or no marker is visible."
    )
    fully_visible: bool = Field(
        description="False if any corner is cut off by the photo edge or hidden"
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="How sure you are of the corner positions"
    )


class OpeningScan(BaseModel):
    marker_visible: bool = Field(
        description="True if a printed black-and-white square marker sheet is visible"
    )
    openings: List[Opening]
    photo_notes: str = Field(
        description="Anything about the photo (angle, blur, lighting, distance) that "
        "will make measurements less reliable. Empty if none."
    )


SYSTEM_PROMPT = """You locate doors and windows in photos from residential and \
commercial construction sites so they can be measured. Measurements are \
computed from the corner points you return, so corner accuracy matters more \
than anything else.

For every door, window, garage door, or framed rough opening you can see:
- Return the four corners of the opening in absolute pixel coordinates of \
the image you were given (origin at the top left).
- Put the corners on the inside edges of the frame or jamb, i.e. the clear \
opening a door slab or window unit fills. For a framed rough opening with no \
unit installed yet, use the inside faces of the studs, header and sill (or \
floor for a door).
- For a door, the bottom corners sit on the floor or threshold.
- Follow the real corners even when the photo is taken at an angle: the four \
points form a skewed shape, not necessarily a rectangle.

The photo may contain a printed black-and-white square marker sheet taped to a \
wall. It is a scale reference, not an opening: never return it as an opening. \
Say whether each opening is on the same flat wall as the marker.

Skip openings that are tiny, mostly hidden, or that you are guessing at. An \
empty list is fine."""


def detect_openings(image_bgr):
    """Ask Claude for the doors and windows in an OpenCV BGR image.

    Returns {"openings": [...], "marker_visible": bool, "photo_notes": str}.
    Corner points are converted back to the original image's pixels. Each
    opening also carries an axis-aligned box (x, y, width, height) for drawing.
    """
    import anthropic

    api_key = get_secret("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Add it to a .env file locally or to "
            "the app's secrets when deployed."
        )
    client = anthropic.Anthropic(api_key=api_key)
    image_b64, scale, (sent_w, sent_h) = encode_for_claude(image_bgr)

    response = client.beta.messages.parse(
        model=DETECT_MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": DETECT_EFFORT},
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": image_b64,
                        },
                    },
                    {
                        "type": "text",
                        "text": f"This image is {sent_w} x {sent_h} pixels. "
                        "Find every door and window and return their corners.",
                    },
                ],
            }
        ],
        output_format=OpeningScan,
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("The door and window scan was declined for this photo.")
    scan = response.parsed_output
    if scan is None:
        raise RuntimeError("The door and window scan did not return a usable result.")
    return openings_from_scan(scan, scale, sent_w, sent_h)


def openings_from_scan(scan, scale, sent_w, sent_h):
    """Convert Claude's answer to plain dicts in original-image pixels."""
    openings = []
    for op in scan.openings:
        corners = []
        for p in (op.top_left, op.top_right, op.bottom_right, op.bottom_left):
            x = min(max(p.x, 0), sent_w) / scale
            y = min(max(p.y, 0), sent_h) / scale
            corners.append((x, y))
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        openings.append(
            {
                "label": op.kind,
                "description": op.description,
                "corners": corners,
                "on_marker_wall": op.on_marker_wall,
                "fully_visible": op.fully_visible,
                "confidence": op.confidence,
                # axis-aligned box, used for drawing and by the defect review
                "x": (min(xs) + max(xs)) / 2,
                "y": (min(ys) + max(ys)) / 2,
                "width": max(xs) - min(xs),
                "height": max(ys) - min(ys),
            }
        )
    # Number openings left to right so the report is easy to follow.
    openings.sort(key=lambda o: o["x"])
    for i, op in enumerate(openings, start=1):
        op["id"] = i
    return {
        "openings": openings,
        "marker_visible": scan.marker_visible,
        "photo_notes": scan.photo_notes,
    }
