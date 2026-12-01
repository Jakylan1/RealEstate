"""Construction defect review of a site photo using Claude's vision."""

import base64
from typing import List, Literal

import anthropic
import cv2
from pydantic import BaseModel, Field

from ai_backend import get_secret

MODEL = "claude-opus-5-5"
MAX_IMAGE_DIM = 1568  # larger images are downscaled by the API anyway

SYSTEM_PROMPT = """You are an experienced construction inspector reviewing a \
photo from a property that is under construction or renovation. Your job is to \
flag visible defects and workmanship issues that a site superintendent or \
developer would want to know about.

Look for things such as: cracks in concrete, masonry or drywall; exposed, \
rusted or poorly covered rebar; honeycombing or spalling in concrete; water \
staining, pooling, or moisture damage; mold; sagging, bowed, twisted or \
out-of-plumb framing; missing or improper fasteners, hangers, blocking or \
bracing; gaps or failures in sheathing, house wrap, flashing or insulation; \
uneven or settling foundations; improper window or door installation; damaged \
materials; and site safety hazards (open edges without guardrails, trip \
hazards, unsupported excavations, exposed wiring).

Only report what you can actually see in the photo. If something might be a \
problem but the photo is not clear enough to tell, include it with severity \
"low" and say what follow-up would confirm it. Do not invent defects to fill \
the list; an empty list is a valid answer when the work looks sound. Write for \
a builder: plain, specific, and practical."""


class Defect(BaseModel):
    title: str = Field(description="Short name of the issue, e.g. 'Diagonal crack in foundation wall'")
    category: Literal[
        "structural",
        "concrete/masonry",
        "framing",
        "water/moisture",
        "envelope",
        "finish/workmanship",
        "safety",
        "other",
    ]
    severity: Literal["high", "medium", "low"] = Field(
        description="high = safety or structural risk, fix before proceeding; "
        "medium = should be corrected; low = minor or needs a closer look"
    )
    location: str = Field(description="Where in the photo, e.g. 'lower left, below the second window'")
    related_part_ids: List[int] = Field(
        description="IDs of detected parts this defect is on or next to (empty if none)"
    )
    description: str = Field(description="What is visible and why it matters")
    recommended_action: str


class DefectReview(BaseModel):
    construction_stage: str = Field(description="e.g. foundation, framing, dry-in, finishes")
    overall_condition: Literal["good", "fair", "poor"]
    summary: str = Field(description="Two or three sentences for the site report")
    defects: List[Defect]
    photo_limitations: str = Field(
        description="Anything about the photo (angle, lighting, distance) that limits the review"
    )


def _encode_image(image_bgr):
    h, w = image_bgr.shape[:2]
    scale = min(1.0, MAX_IMAGE_DIM / max(h, w))
    if scale < 1.0:
        image_bgr = cv2.resize(
            image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Could not encode the image")
    return base64.standard_b64encode(buf.tobytes()).decode("utf-8"), scale


def _parts_text(detections, scale, measured_rows):
    if not detections:
        return "The part detector found no parts in this photo."
    sizes = {r["id"]: r for r in measured_rows or []}
    lines = []
    for det in detections:
        x1 = int((det["x"] - det["width"] / 2) * scale)
        y1 = int((det["y"] - det["height"] / 2) * scale)
        x2 = int((det["x"] + det["width"] / 2) * scale)
        y2 = int((det["y"] + det["height"] / 2) * scale)
        line = f"#{det['id']} {det['label']} at pixels ({x1},{y1})-({x2},{y2})"
        row = sizes.get(det["id"])
        if row and row.get("width_in"):
            line += f", estimated {row['width_est']} wide x {row['height_est']} tall"
        lines.append(line)
    return "Parts found by the detector:\n" + "\n".join(lines)


def review_defects(image_bgr, detections, measured_rows=None, notes=""):
    """Ask Claude to flag visible defects. Returns a DefectReview."""
    api_key = get_secret("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Add it to a .env file locally or to "
            "the app's secrets when deployed."
        )
    client = anthropic.Anthropic(api_key=api_key)
    image_b64, scale = _encode_image(image_bgr)

    prompt = _parts_text(detections, scale, measured_rows)
    if notes.strip():
        prompt += f"\n\nNotes from the person who took the photo: {notes.strip()}"
    prompt += (
        "\n\nReview this photo for construction defects. Reference part IDs "
        "where a defect is on or next to a detected part."
    )

    response = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "medium"},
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
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        output_format=DefectReview,
    )

    if response.stop_reason == "refusal":
        raise RuntimeError("The defect review was declined for this photo.")
    if response.parsed_output is None:
        raise RuntimeError("The defect review did not return a usable result.")
    return response.parsed_output
