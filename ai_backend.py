"""Part detection with the hosted Roboflow model.

The API key is read from the environment (or a local .env file) or from
Streamlit secrets when deployed. It is never printed or logged.
"""

import os
import tempfile
from functools import lru_cache

import cv2
from dotenv import load_dotenv

load_dotenv()

ROBOFLOW_PROJECT = "real-structure-v2"
ROBOFLOW_VERSION = 2
MAX_DIM = 1024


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


@lru_cache(maxsize=1)
def _load_model():
    from roboflow import Roboflow

    api_key = get_secret("ROBOFLOW_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY is not set. Add it to a .env file locally or to "
            "the app's secrets when deployed."
        )
    rf = Roboflow(api_key=api_key)
    project = rf.workspace().project(ROBOFLOW_PROJECT)
    return project.version(ROBOFLOW_VERSION).model


def resize_image(image, max_dim=MAX_DIM):
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image, 1.0
    scale = max_dim / max(h, w)
    resized = cv2.resize(
        image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
    )
    return resized, scale


def analyze_image(image, confidence=40, overlap=30):
    """Detect building parts in an OpenCV BGR image.

    Returns {"detections": [...]} with box coordinates already converted back
    to the original image's pixels (center x/y, width, height).
    """
    model = _load_model()
    resized, scale = resize_image(image)

    # Each request gets its own temp file so simultaneous users never collide.
    fd, temp_path = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    try:
        cv2.imwrite(temp_path, resized)
        prediction = model.predict(
            temp_path, confidence=confidence, overlap=overlap
        ).json()
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass

    detections = []
    for pred in prediction.get("predictions", []):
        detections.append(
            {
                "label": pred["class"],
                "confidence": round(float(pred["confidence"]), 3),
                "x": pred["x"] / scale,
                "y": pred["y"] / scale,
                "width": pred["width"] / scale,
                "height": pred["height"] / scale,
            }
        )
    # Number parts left to right, top to bottom so the report is easy to follow.
    detections.sort(key=lambda d: (round(d["y"] / 200), d["x"]))
    for i, det in enumerate(detections, start=1):
        det["id"] = i
    return {"detections": detections}
