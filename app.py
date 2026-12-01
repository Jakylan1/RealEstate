import base64
import html
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import ai_backend
import measurements as meas

st.set_page_config(page_title="Site Inspector AI", page_icon="🏗️", layout="wide")

SEVERITY_COLORS = {"high": "#d32f2f", "medium": "#f57c00", "low": "#fbc02d"}
SEVERITY_BGR = {"high": (47, 47, 211), "medium": (0, 124, 245), "low": (45, 192, 251)}
PART_BGR = (80, 175, 76)


# ---------------------------------------------------------------------------
# Optional password gate (set APP_PASSWORD in secrets to turn it on)
# ---------------------------------------------------------------------------
def password_ok():
    required = ai_backend.get_secret("APP_PASSWORD")
    if not required:
        return True
    if st.session_state.get("authed"):
        return True
    st.title("🏗️ Site Inspector AI")
    pw = st.text_input("Access code", type="password")
    if pw:
        if pw == required:
            st.session_state["authed"] = True
            st.rerun()
        else:
            st.error("That code isn't right.")
    return False


if not password_ok():
    st.stop()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def box_corners(det):
    x1 = int(det["x"] - det["width"] / 2)
    y1 = int(det["y"] - det["height"] / 2)
    x2 = int(det["x"] + det["width"] / 2)
    y2 = int(det["y"] + det["height"] / 2)
    return x1, y1, x2, y2


def draw_annotations(image_bgr, rows, defect_parts):
    out = image_bgr.copy()
    h, w = out.shape[:2]
    thickness = max(2, int(max(h, w) / 500))
    font_scale = max(0.6, max(h, w) / 1600)
    for row in rows:
        x1, y1, x2, y2 = box_corners(row)
        color = SEVERITY_BGR[defect_parts[row["id"]]] if row["id"] in defect_parts else PART_BGR
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = f"#{row['id']} {row['label']}"
        if row.get("width_in"):
            label += f"  {row['width_est']} x {row['height_est']}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        ty = max(y1, th + base + 4)
        cv2.rectangle(out, (x1, ty - th - base - 4), (x1 + tw + 6, ty), color, -1)
        cv2.putText(out, label, (x1 + 3, ty - base - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def defect_part_map(review):
    """part id -> worst severity of the defects that reference it."""
    rank = {"low": 1, "medium": 2, "high": 3}
    result = {}
    if not review:
        return result
    for d in review.defects:
        for pid in d.related_part_ids:
            if rank[d.severity] > rank.get(result.get(pid), 0):
                result[pid] = d.severity
    return result


def parts_table(rows, basis):
    return pd.DataFrame(
        [
            {
                "#": r["id"],
                "Part": r["label"],
                "Confidence": f"{r['confidence'] * 100:.0f}%",
                "Width (est.)": r["width_est"],
                "Height (est.)": r["height_est"],
                "Face area (est.)": r["area_est"],
                "Scale based on": basis,
            }
            for r in rows
        ]
    )


def html_report(file_name, annotated_rgb, table, review, basis, notes):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 85])
    img_b64 = base64.b64encode(buf.tobytes()).decode() if ok else ""
    esc = html.escape
    defects_html = ""
    if review is None:
        defects_html = "<p>Defect review was not run for this photo.</p>"
    elif not review.defects:
        defects_html = "<p>No visible defects were flagged.</p>"
    else:
        for d in review.defects:
            parts = ", ".join(f"#{p}" for p in d.related_part_ids) or "none"
            defects_html += (
                f'<div class="defect" style="border-left:6px solid {SEVERITY_COLORS[d.severity]}">'
                f"<h3>{esc(d.title)} <small>({esc(d.severity)} · {esc(d.category)})</small></h3>"
                f"<p><b>Where:</b> {esc(d.location)} &nbsp; <b>Parts:</b> {esc(parts)}</p>"
                f"<p>{esc(d.description)}</p>"
                f"<p><b>Recommended action:</b> {esc(d.recommended_action)}</p></div>"
            )
    summary = ""
    if review is not None:
        summary = (
            f"<p><b>Stage:</b> {esc(review.construction_stage)} &nbsp; "
            f"<b>Overall condition:</b> {esc(review.overall_condition)}</p>"
            f"<p>{esc(review.summary)}</p>"
            f"<p><i>Photo limitations: {esc(review.photo_limitations)}</i></p>"
        )
    notes_html = f"<p><b>Inspector notes:</b> {esc(notes)}</p>" if notes.strip() else ""
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>Site inspection - {esc(file_name)}</title>
<style>body{{font-family:Arial,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#222}}
img{{max-width:100%}} table{{border-collapse:collapse;width:100%;font-size:14px}}
td,th{{border:1px solid #ccc;padding:6px;text-align:left}} th{{background:#f3f3f3}}
.defect{{padding:4px 12px;margin:12px 0;background:#fafafa}} small{{color:#666;font-weight:normal}}
.note{{color:#666;font-size:13px}}</style></head><body>
<h1>Site inspection report</h1>
<p>Photo: {esc(file_name)} &nbsp;·&nbsp; Generated {datetime.now():%Y-%m-%d %H:%M}</p>
{notes_html}{summary}
<img src="data:image/jpeg;base64,{img_b64}">
<h2>Defects</h2>{defects_html}
<h2>Parts and measurements</h2>{table.to_html(index=False, escape=True)}
<p class="note">Measurements are estimates from a single photo, scaled from: {esc(basis)}.
They assume parts are roughly in the same plane facing the camera. Verify with a tape
measure before using them for ordering or compliance. Defects are AI-flagged for review
by a qualified person and are not a substitute for a licensed inspection.</p>
</body></html>"""


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.header("Settings")
unit = st.sidebar.selectbox("Measurement units", ["ft", "in", "m", "cm"], index=0)
confidence = st.sidebar.slider("Detection confidence (%)", 10, 90, 40, 5)
run_defects = st.sidebar.checkbox("Run defect review", value=True)
st.sidebar.caption(
    "Tip: shoot straight on, with a door or a tape measure in the frame, for the best measurements."
)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
st.title("🏗️ Site Inspector AI")
st.write(
    "Upload a photo from a property under construction. The app identifies building parts, "
    "estimates their sizes, and flags visible defects."
)

uploaded = st.file_uploader("Site photo", type=["jpg", "jpeg", "png"])
notes = st.text_area("Notes for the reviewer (optional)",
                     placeholder="e.g. North foundation wall, poured 3 weeks ago")

if not uploaded:
    st.info("Upload a photo to begin.")
    st.stop()

image_pil = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
image_bgr = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
file_key = f"{uploaded.name}-{uploaded.size}"

if st.button("Run inspection", type="primary"):
    st.session_state.pop("result", None)
    try:
        with st.spinner("Finding building parts..."):
            detected = ai_backend.analyze_image(image_bgr, confidence=confidence)["detections"]
        auto_scale, _ = meas.scale_from_standards(detected)
        review = None
        review_error = None
        if run_defects:
            with st.spinner("Reviewing the photo for defects (this can take up to a minute)..."):
                try:
                    from defects import review_defects

                    review = review_defects(
                        image_bgr, detected, meas.measure(detected, auto_scale, unit), notes
                    )
                except Exception as e:  # keep the detection results even if review fails
                    review_error = str(e)
        st.session_state["result"] = {
            "key": file_key,
            "detections": detected,
            "review": review,
            "review_error": review_error,
        }
    except Exception as e:
        st.error(f"Analysis failed: {e}")

result = st.session_state.get("result")
if not result or result["key"] != file_key:
    st.image(image_pil, caption="Uploaded photo", width="stretch")
    st.stop()

detections = result["detections"]
review = result["review"]

# ---------------------------- Scale ----------------------------------------
st.subheader("Measurement scale")
options = ["Standard sizes (automatic)"]
if detections:
    options.append("A part I know the size of")
scale_mode = st.radio("Scale measurements from", options, horizontal=True)

inches_per_px = None
basis = "no reference"
if scale_mode == "A part I know the size of":
    c1, c2, c3 = st.columns([2, 1, 1])
    ref_id = c1.selectbox(
        "Reference part",
        [d["id"] for d in detections],
        format_func=lambda i: f"#{i} {next(d['label'] for d in detections if d['id'] == i)}",
    )
    dimension = c2.radio("Known dimension", ["height", "width"])
    real_value = c3.number_input(f"Real {dimension} ({unit})", min_value=0.0, value=0.0, step=0.5)
    ref = next(d for d in detections if d["id"] == ref_id)
    if real_value > 0:
        inches_per_px = meas.scale_from_reference(ref, dimension, real_value, unit)
        basis = f"#{ref_id} {ref['label']} {dimension} = {real_value:g} {unit} (entered)"
    else:
        st.caption("Enter the real size of the reference part to calculate measurements.")
else:
    inches_per_px, used = meas.scale_from_standards(detections)
    if inches_per_px:
        names = ", ".join(f"#{d['id']} {d['label']}" for d in used)
        basis = f"standard sizes of {names}"
        st.caption(f"Scaled from standard sizes of: {names}. Switch to a known part for better accuracy.")
    else:
        st.warning(
            "No part with a standard size (like a door) was found. Choose "
            "\"A part I know the size of\" and enter one real measurement."
        )

rows = meas.measure(detections, inches_per_px, unit)
defect_parts = defect_part_map(review)
annotated_rgb = cv2.cvtColor(draw_annotations(image_bgr, rows, defect_parts), cv2.COLOR_BGR2RGB)

# ---------------------------- Results --------------------------------------
st.image(annotated_rgb, caption="Detected parts (red/orange/yellow boxes have defects nearby)",
         width="stretch")

left, right = st.columns([3, 2])

with left:
    st.subheader(f"Parts and measurements ({len(rows)})")
    table = parts_table(rows, basis)
    if rows:
        st.dataframe(table, hide_index=True, width="stretch")
    else:
        st.info("No building parts were detected. Try lowering the detection confidence.")
    st.caption("Sizes are estimates from one photo. Verify with a tape measure before ordering materials.")

with right:
    st.subheader("Defects")
    if result["review_error"]:
        st.error(f"Defect review failed: {result['review_error']}")
    elif review is None:
        st.info("Defect review was turned off for this run.")
    else:
        st.markdown(
            f"**Stage:** {review.construction_stage} · **Overall:** {review.overall_condition}"
        )
        st.write(review.summary)
        if not review.defects:
            st.success("No visible defects flagged.")
        order = {"high": 0, "medium": 1, "low": 2}
        for d in sorted(review.defects, key=lambda d: order[d.severity]):
            color = SEVERITY_COLORS[d.severity]
            parts = ", ".join(f"#{p}" for p in d.related_part_ids)
            with st.container(border=True):
                st.markdown(
                    f"<span style='background:{color};color:white;padding:2px 8px;"
                    f"border-radius:4px;font-size:0.8em'>{d.severity.upper()}</span> "
                    f"**{html.escape(d.title)}**",
                    unsafe_allow_html=True,
                )
                st.caption(f"{d.category} · {d.location}" + (f" · parts {parts}" if parts else ""))
                st.write(d.description)
                st.markdown(f"**Action:** {d.recommended_action}")
        st.caption(f"Photo limitations: {review.photo_limitations}")

# ---------------------------- Downloads ------------------------------------
st.subheader("Export")
d1, d2 = st.columns(2)
base_name = uploaded.name.rsplit(".", 1)[0]
d1.download_button(
    "Download report (HTML, printable to PDF)",
    html_report(uploaded.name, annotated_rgb, table, review, basis, notes),
    file_name=f"{base_name}-inspection.html",
    mime="text/html",
)
export = table.copy()
if review is not None:
    defect_rows = pd.DataFrame(
        [
            {
                "Defect": d.title,
                "Severity": d.severity,
                "Category": d.category,
                "Location": d.location,
                "Parts": " ".join(f"#{p}" for p in d.related_part_ids),
                "Description": d.description,
                "Recommended action": d.recommended_action,
            }
            for d in review.defects
        ]
    )
    csv = export.to_csv(index=False) + "\n" + defect_rows.to_csv(index=False)
else:
    csv = export.to_csv(index=False)
d2.download_button("Download data (CSV)", csv, file_name=f"{base_name}-inspection.csv", mime="text/csv")

st.caption(
    "AI-flagged results are for review by a qualified person and are not a substitute "
    "for a licensed inspection."
)
