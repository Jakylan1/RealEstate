"""Checks the measuring math on generated photos with a known answer.

Each test paints a wall with the printed marker and a 36 x 80 in door, then
tilts the "camera" with a perspective warp, like a photo taken at an angle.
The door corners stand in for what Claude returns.
"""

import sys

import cv2
import numpy as np
import pytest

import ai_backend
import marker
import measurements as meas

PX_PER_IN = 12
DOOR_W, DOOR_H = 36.0, 80.0


def make_scene(tilt):
    wall_w, wall_h = 140, 100  # inches
    wall = np.full((wall_h * PX_PER_IN, wall_w * PX_PER_IN, 3), 205, np.uint8)
    # door: left edge 20 in, top 10 in
    door = np.array([[20, 10], [20 + DOOR_W, 10], [20 + DOOR_W, 10 + DOOR_H], [20, 10 + DOOR_H]],
                    np.float32) * PX_PER_IN
    cv2.fillPoly(wall, [np.int32(door)], (90, 60, 40))
    # marker: 7 in, white margin around it, at x=75 in, y=40 in
    side = int(meas.MARKER_SIZE_IN * PX_PER_IN)
    m = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(meas.MARKER_DICT),
                                      meas.MARKER_ID, side, borderBits=1)
    mx, my = 75 * PX_PER_IN, 40 * PX_PER_IN
    pad = PX_PER_IN
    wall[my - pad:my + side + pad, mx - pad:mx + side + pad] = 255
    wall[my:my + side, mx:mx + side] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)

    h, w = wall.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[0, tilt], [w, 0], [w, h], [0, h - tilt]])  # left side farther away
    H = cv2.getPerspectiveTransform(src, dst)
    photo = cv2.warpPerspective(wall, H, (w, h))
    door_in_photo = cv2.perspectiveTransform(door.reshape(-1, 1, 2), H).reshape(-1, 2)
    return photo, [tuple(p) for p in door_in_photo]


def opening(corners, on_marker_wall=True):
    return {"id": 1, "label": "door", "description": "test door", "corners": corners,
            "on_marker_wall": on_marker_wall, "fully_visible": True, "confidence": "high"}


@pytest.mark.parametrize("ppi,tilt", [(12, 0), (12, 150), (12, 300), (28, 350), (28, 700)])
def test_marker_measures_door_within_half_inch(ppi, tilt, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "PX_PER_IN", ppi)
    photo, door = make_scene(tilt)
    corners = meas.find_marker(photo)
    assert corners is not None
    (row,) = meas.measure([opening(door)], "in", marker_corners=corners)
    assert row["method"] == meas.METHOD_MARKER
    assert abs(row["width_in"] - DOOR_W) < 0.5
    assert abs(row["height_in"] - DOOR_H) < 0.5


def test_corner_error_of_a_few_pixels_stays_small():
    """Claude's corners won't be perfect; 4 px of error should cost well under 1 in."""
    photo, door = make_scene(150)
    corners = meas.find_marker(photo)
    rng = np.random.default_rng(0)
    noisy = [(x + rng.uniform(-4, 4), y + rng.uniform(-4, 4)) for x, y in door]
    (row,) = meas.measure([opening(noisy)], "in", marker_corners=corners)
    assert abs(row["width_in"] - DOOR_W) < 1
    assert abs(row["height_in"] - DOOR_H) < 1


def test_opening_on_other_wall_is_not_measured():
    photo, door = make_scene(0)
    corners = meas.find_marker(photo)
    (row,) = meas.measure([opening(door, on_marker_wall=False)], "in", marker_corners=corners)
    assert row["width_in"] is None
    assert "marker" in row["note"]


def test_no_marker_found_on_plain_photo():
    assert meas.find_marker(np.full((600, 800, 3), 200, np.uint8)) is None


def test_known_size_fallback():
    photo, door = make_scene(0)
    op = opening(door)
    ipp = meas.scale_from_reference(op, "height", 80, "in")
    (row,) = meas.measure([op], "in", inches_per_px=ipp)
    assert row["method"] == meas.METHOD_REFERENCE
    assert abs(row["width_in"] - DOOR_W) < 0.5
    ipp_ft = meas.scale_from_reference(op, "height", 80 / 12, "ft")
    assert ipp_ft == pytest.approx(ipp)


def test_no_scale_gives_note():
    (row,) = meas.measure([opening([(0, 0), (10, 0), (10, 20), (0, 20)])], "in")
    assert row["width_in"] is None and row["width_est"] == "-"


def test_format_length():
    assert meas.format_length(35.8, "in") == "36 in"
    assert meas.format_length(35.6, "in") == "35.5 in"
    assert meas.format_length(80, "ft") == "6' 8\""


def test_printed_sheet_marker_is_found_and_seven_inches():
    page = cv2.cvtColor(np.array(marker.marker_sheet_image()), cv2.COLOR_GRAY2BGR)
    corners = meas.find_marker(page)
    assert corners is not None
    assert meas.marker_side_px(corners) / marker.DPI == pytest.approx(meas.MARKER_SIZE_IN, abs=0.02)
    assert marker.marker_sheet_pdf().startswith(b"%PDF")


def test_resized_size_matches_api_limits():
    assert ai_backend.resized_size(1000, 800) == (1000, 800)
    w, h = ai_backend.resized_size(4032, 3024)  # typical phone photo
    assert w <= 2576 and np.ceil(w / 28) * np.ceil(h / 28) <= 4784


def test_scan_corners_scaled_back_to_original_pixels():
    P = ai_backend.Point
    scan = ai_backend.OpeningScan(
        marker_visible=True, photo_notes="",
        openings=[ai_backend.Opening(
            kind="window", description="w", top_left=P(x=100, y=50), top_right=P(x=200, y=50),
            bottom_right=P(x=200, y=150), bottom_left=P(x=100, y=150),
            on_marker_wall=True, fully_visible=True, confidence="high")],
    )
    out = ai_backend.openings_from_scan(scan, 0.5, 1000, 800)
    op = out["openings"][0]
    assert op["corners"][0] == (200, 100)
    assert op["width"] == 200 and op["id"] == 1


def test_marker_on_side_wall_is_not_used():
    """Marker taped on a side wall (edges converge) must not size a door that faces the camera."""
    door = [(345, 160), (1170, 165), (1090, 1870), (400, 1865)]
    side_wall_marker = np.array([(239, 795), (297, 793), (324, 944), (269, 963)], float)
    (row,) = meas.measure([opening(door)], "in", marker_corners=side_wall_marker)
    assert row["width_in"] is None
    assert "different wall" in row["note"]


@pytest.mark.parametrize("tilt", [0, 150, 300])
def test_marker_on_same_wall_passes_wall_check(tilt):
    photo, door = make_scene(tilt)
    assert meas.marker_wall_mismatch(door, meas.find_marker(photo)) < 1
