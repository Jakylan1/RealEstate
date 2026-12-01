"""Turn pixel boxes into real-world size estimates.

A single photo has no built-in scale, so we need one known size:
  * the user tells us the real size of one detected part (most accurate), or
  * we fall back to standard sizes for common parts (for example, interior and
    exterior doors are usually 80 in tall).

Every number is an estimate. It assumes the parts sit roughly in the same flat
plane facing the camera; angled shots and depth differences add error.
"""

from statistics import median

# keyword in the label -> (dimension, typical size in inches)
STANDARD_SIZES = [
    ("garage", ("height", 84.0)),  # standard residential garage door, 7 ft
    ("door", ("height", 80.0)),  # standard door, 6 ft 8 in
    ("cmu", ("height", 8.0)),  # concrete masonry unit (nominal)
    ("block", ("height", 8.0)),
    ("brick", ("height", 2.25)),  # modular brick
]

UNITS = {
    "in": 1.0,
    "ft": 12.0,
    "cm": 1 / 2.54,
    "m": 100 / 2.54,
}


def standard_size_for(label):
    """Return (dimension, inches) if the label matches a standard part, else None."""
    name = label.lower()
    for keyword, size in STANDARD_SIZES:
        if keyword in name:
            return size
    return None


def scale_from_reference(detection, dimension, real_value, unit):
    """Inches per pixel from a user-entered reference size."""
    pixels = detection["height"] if dimension == "height" else detection["width"]
    if pixels <= 0 or real_value <= 0:
        return None
    return (real_value * UNITS[unit]) / pixels


def scale_from_standards(detections):
    """Inches per pixel from parts with a standard size (median of matches)."""
    scales = []
    used = []
    for det in detections:
        size = standard_size_for(det["label"])
        if not size:
            continue
        dimension, inches = size
        pixels = det["height"] if dimension == "height" else det["width"]
        if pixels > 0:
            scales.append(inches / pixels)
            used.append(det)
    if not scales:
        return None, []
    return median(scales), used


def format_length(inches, unit):
    if unit == "ft":
        feet = int(inches // 12)
        rem = inches - feet * 12
        if round(rem) == 12:
            feet, rem = feet + 1, 0
        return f"{feet}' {rem:.0f}\""
    value = inches / UNITS[unit]
    return f"{value:.1f} {unit}"


def measure(detections, inches_per_px, unit):
    """Attach width/height/area estimates to each detection (returns new dicts)."""
    rows = []
    for det in detections:
        row = dict(det)
        if inches_per_px:
            w_in = det["width"] * inches_per_px
            h_in = det["height"] * inches_per_px
            row["width_in"] = w_in
            row["height_in"] = h_in
            row["width_est"] = format_length(w_in, unit)
            row["height_est"] = format_length(h_in, unit)
            area_sqft = (w_in * h_in) / 144.0
            row["area_est"] = (
                f"{area_sqft:.1f} sq ft"
                if unit in ("in", "ft")
                else f"{area_sqft * 0.092903:.2f} sq m"
            )
        else:
            row["width_in"] = row["height_in"] = None
            row["width_est"] = row["height_est"] = row["area_est"] = "needs a reference size"
        rows.append(row)
    return rows
