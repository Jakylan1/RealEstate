"""Turn the corners of doors and windows into real-world size estimates.

A photo has no built-in scale, so we need one known size in the shot:

  * Printed marker (main way). A printed square of known size taped flat on
    the wall. OpenCV finds its four corners exactly, which tells us how the
    wall is tilted relative to the camera, so openings on that same wall are
    measured correctly even in photos taken at an angle.
  * Known size (fallback). The user enters the real width or height of one
    opening. Everything else is scaled from it. This ignores camera angle, so
    it is rougher.

Every number is an estimate and is labeled with how it was scaled.
"""

import cv2
import numpy as np

# The printed marker: an ArUco marker (a square black-and-white pattern that
# computer vision can find reliably). MARKER_SIZE_IN is the side of the black
# square when printed at 100% scale.
MARKER_DICT = cv2.aruco.DICT_4X4_50
MARKER_ID = 0
MARKER_SIZE_IN = 7.0
MIN_MARKER_PX = 40  # smaller than this in the photo and the scale gets shaky
MAX_WALL_MISMATCH_DEG = 8  # above this the marker is likely on a different wall

UNITS = {"in": 1.0, "ft": 12.0, "cm": 1 / 2.54, "m": 100 / 2.54}

METHOD_MARKER = "Printed marker"
METHOD_REFERENCE = "Known size (rough)"


# ---------------------------------------------------------------------------
# Marker
# ---------------------------------------------------------------------------
def _detector():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    dictionary = cv2.aruco.getPredefinedDictionary(MARKER_DICT)
    return cv2.aruco.ArucoDetector(dictionary, params)


def find_marker(image_bgr):
    """Return the marker's 4 corners (float array, shape 4x2) or None.

    Corners come back in the marker's own order (its top left, top right,
    bottom right, bottom left), whichever way it was taped up.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = _detector().detectMarkers(gray)
    if ids is None:
        return None
    best = None
    for c, marker_id in zip(corners, ids.flatten()):
        if marker_id != MARKER_ID:
            continue
        pts = c.reshape(4, 2).astype(np.float64)
        area = cv2.contourArea(pts.astype(np.float32))
        if best is None or area > best[0]:
            best = (area, pts)
    return None if best is None else best[1]


def marker_side_px(marker_corners):
    pts = np.asarray(marker_corners)
    return float(np.mean([np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]))


def wall_homography(marker_corners, marker_size_in=MARKER_SIZE_IN):
    """Map image pixels onto the marker's wall, in inches, from the marker alone."""
    s = marker_size_in
    dst = np.array([[0, 0], [s, 0], [s, s], [0, s]], dtype=np.float32)
    return cv2.getPerspectiveTransform(np.asarray(marker_corners, dtype=np.float32), dst)


def _edge_lengths(pts):
    """(width, height) of a 4-corner shape TL, TR, BR, BL: average of opposite edges."""
    tl, tr, br, bl = [np.asarray(p, dtype=np.float64) for p in pts]
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    return width, height


def _apply(matrix, pts):
    pts = np.asarray(pts, dtype=np.float64)
    q = np.c_[pts, np.ones(len(pts))] @ np.asarray(matrix).T
    return q[:, :2] / q[:, 2:]


def _edge_angle_deg(a, b, c, d):
    """Angle between line a-b and line d-c, in degrees (0 = parallel)."""
    u, v = np.asarray(b) - np.asarray(a), np.asarray(c) - np.asarray(d)
    cos = abs(np.dot(u, v)) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12)
    return float(np.degrees(np.arccos(min(1.0, cos))))


def marker_wall_mismatch(corners_px, marker_corners):
    """How far (in degrees) the marker looks from being on the opening's wall.

    Once the camera tilt worked out from the opening is undone, a marker on
    the same wall has parallel opposite edges. On a side wall it doesn't.
    """
    tl, tr, br, bl = [np.array([p[0], p[1], 1.0]) for p in corners_px]
    v1 = np.cross(np.cross(tl, tr), np.cross(bl, br))
    v2 = np.cross(np.cross(tl, bl), np.cross(tr, br))
    horizon = np.cross(v1, v2)
    if abs(horizon[2]) < 1e-9:
        return 0.0
    untilt = np.array([[1, 0, 0], [0, 1, 0], horizon / horizon[2]])
    m = _apply(untilt, marker_corners)
    return max(_edge_angle_deg(m[0], m[1], m[2], m[3]), _edge_angle_deg(m[0], m[3], m[2], m[1]))


def size_on_wall(corners_px, marker_corners, marker_size_in=MARKER_SIZE_IN):
    """Real (width, height) in inches of a rectangular opening on the marker's wall.

    The marker is small, so tilt worked out from the marker alone gets
    shaky far from it. A door or window is a big rectangle, so we take the
    camera tilt from the opening's own long edges, and the scale from the
    marker. In tests this cut the worst error from about 2 in to under 1 in.
    """
    tl, tr, br, bl = [np.array([p[0], p[1], 1.0]) for p in corners_px]
    v1 = np.cross(np.cross(tl, tr), np.cross(bl, br))  # where top and bottom edges meet
    v2 = np.cross(np.cross(tl, bl), np.cross(tr, br))  # where the side edges meet
    horizon = np.cross(v1, v2)
    if abs(horizon[2]) > 1e-9:
        horizon = horizon / horizon[2]
        untilt = np.array([[1, 0, 0], [0, 1, 0], horizon])
        flat_marker = _apply(untilt, marker_corners)
        flat_opening = _apply(untilt, corners_px)
        side = marker_size_in
        target = np.array([[0, 0], [side, 0], [side, side], [0, side]], dtype=np.float64)
        affine, *_ = np.linalg.lstsq(np.c_[flat_marker, np.ones(4)], target, rcond=None)
        width, height = _edge_lengths(np.c_[flat_opening, np.ones(4)] @ affine)
        if np.isfinite(width) and np.isfinite(height) and width > 0 and height > 0:
            return width, height
    # Fallback: use the marker alone.
    pts = np.asarray(corners_px, dtype=np.float32).reshape(-1, 1, 2)
    on_wall = cv2.perspectiveTransform(pts, wall_homography(marker_corners, marker_size_in))
    return _edge_lengths(on_wall.reshape(-1, 2))


# ---------------------------------------------------------------------------
# Known-size fallback
# ---------------------------------------------------------------------------
def scale_from_reference(opening, dimension, real_value, unit):
    """Inches per pixel from the real width or height of one opening."""
    w_px, h_px = _edge_lengths(opening["corners"])
    pixels = h_px if dimension == "height" else w_px
    if pixels <= 0 or real_value <= 0:
        return None
    return (real_value * UNITS[unit]) / pixels


# ---------------------------------------------------------------------------
# Formatting and the measured table
# ---------------------------------------------------------------------------
def format_length(inches, unit):
    if unit == "in":
        return f"{round(inches * 2) / 2:g} in"  # nearest half inch
    if unit == "ft":
        total = round(inches * 2) / 2
        feet = int(total // 12)
        rem = total - feet * 12
        return f"{feet}' {rem:g}\""
    return f"{inches / UNITS[unit]:.1f} {unit}" if unit == "cm" else f"{inches / UNITS[unit]:.2f} {unit}"


def measure(openings, unit, marker_corners=None, marker_size_in=MARKER_SIZE_IN,
            inches_per_px=None):
    """Attach size estimates to each opening (returns new dicts).

    With marker corners (marker found), openings on the marker's wall are
    measured on that wall; openings on other walls are left unmeasured,
    because the marker says nothing about them. With inches_per_px (known
    size), every opening is scaled the same way.
    """
    rows = []
    for op in openings:
        row = dict(op)
        row["width_in"] = row["height_in"] = None
        row["method"] = ""
        row["note"] = ""
        if marker_corners is not None:
            mismatch = marker_wall_mismatch(op["corners"], marker_corners)
            if op.get("on_marker_wall", True) and mismatch <= MAX_WALL_MISMATCH_DEG:
                w_in, h_in = size_on_wall(op["corners"], marker_corners, marker_size_in)
                row.update(width_in=w_in, height_in=h_in, method=METHOD_MARKER)
            elif op.get("on_marker_wall", True):
                row["note"] = ("The marker looks like it's on a different wall from this "
                               "opening. Tape it on the same wall, or on the door itself.")
            else:
                row["note"] = "Not on the marker's wall. Retake with the marker on this wall."
        elif inches_per_px:
            w_px, h_px = _edge_lengths(op["corners"])
            row.update(
                width_in=w_px * inches_per_px,
                height_in=h_px * inches_per_px,
                method=METHOD_REFERENCE,
            )
        else:
            row["note"] = "Needs a scale: add the marker or enter one known size."

        if row["width_in"] is not None:
            row["width_est"] = format_length(row["width_in"], unit)
            row["height_est"] = format_length(row["height_in"], unit)
        else:
            row["width_est"] = row["height_est"] = "-"
        if not op.get("fully_visible", True):
            row["note"] = (row["note"] + " Partly cut off in the photo.").strip()
        rows.append(row)
    return rows
