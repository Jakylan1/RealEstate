import base64
import html
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import ai_backend
import marker
import measurements as meas

st.set_page_config(page_title="Site Inspector AI", page_icon="🏗️", layout="centered")

SEVERITY_COLORS = {"high": "#d32f2f", "medium": "#f57c00", "low": "#fbc02d"}
OPENING_BGR = (80, 175, 76)  # green: measured
UNMEASURED_BGR = (0, 140, 255)  # orange: found but not measured
MARKER_BGR = (230, 120, 30)  # blue: the scale marker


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
@st.cache_data
def marker_pdf():
    return marker.marker_sheet_pdf()


def draw_annotations(image_bgr, rows, marker_corners):
    out = image_bgr.copy()
    h, w = out.shape[:2]
    thickness = max(2, int(max(h, w) / 400))
    font_scale = max(0.6, max(h, w) / 1400)
    if marker_corners is not None:
        cv2.polylines(out, [np.int32(marker_corners)], True, MARKER_BGR, thickness + 1)
    for row in rows:
        color = OPENING_BGR if row["width_in"] is not None else UNMEASURED_BGR
        pts = np.int32(row["corners"])
        cv2.polylines(out, [pts], True, color, thickness, cv2.LINE_AA)
        label = f"#{row['id']} {row['label']}"
        if row["width_in"] is not None:
            label += f"  {row['width_est']} x {row['height_est']}"
        x1 = int(min(p[0] for p in row["corners"]))
        y1 = int(min(p[1] for p in row["corners"]))
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        ty = max(y1, th + base + 4)
        x1 = min(max(x1, 0), max(w - tw - 6, 0))
        cv2.rectangle(out, (x1, ty - th - base - 4), (x1 + tw + 6, ty), color, -1)
        cv2.putText(out, label, (x1 + 3, ty - base - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def openings_table(rows):
    return pd.DataFrame(
        [
            {
                "#": r["id"],
                "Opening": r["label"],
                "Description": r["description"],
                "Width (est.)": r["width_est"],
                "Height (est.)": r["height_est"],
                "Scaled by": r["method"] or "-",
                "AI corner confidence": r["confidence"],
                "Note": r["note"],
            }
            for r in rows
        ]
    )


def html_report(file_name, annotated_rgb, table, basis, notes, review, photo_notes):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 85])
    img_b64 = base64.b64encode(buf.tobytes()).decode() if ok else ""
    esc = html.escape
    defects_html = ""
    if review is not None:
        items = "".join(
            f'<div class="defect" style="border-left:6px solid {SEVERITY_COLORS[d.severity]}">'
            f"<h3>{esc(d.title)} <small>({esc(d.severity)} · {esc(d.category)})</small></h3>"
            f"<p><b>Where:</b> {esc(d.location)}</p><p>{esc(d.description)}</p>"
            f"<p><b>Recommended action:</b> {esc(d.recommended_action)}</p></div>"
            for d in review.defects
        ) or "<p>No visible defects were flagged.</p>"
        defects_html = f"<h2>Defects</h2><p>{esc(review.summary)}</p>{items}"
    notes_html = f"<p><b>Notes:</b> {esc(notes)}</p>" if notes.strip() else ""
    photo_html = f"<p><i>Photo notes: {esc(photo_notes)}</i></p>" if photo_notes else ""
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>Door and window measurements - {esc(file_name)}</title>
<style>body{{font-family:Arial,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#222}}
img{{max-width:100%}} table{{border-collapse:collapse;width:100%;font-size:14px}}
td,th{{border:1px solid #ccc;padding:6px;text-align:left}} th{{background:#f3f3f3}}
.defect{{padding:4px 12px;margin:12px 0;background:#fafafa}} small{{color:#666;font-weight:normal}}
.note{{color:#666;font-size:13px}}</style></head><body>
<h1>Door and window measurements</h1>
<p>Photo: {esc(file_name)} &nbsp;·&nbsp; Generated {datetime.now():%Y-%m-%d %H:%M}</p>
{notes_html}<p><b>Scale:</b> {esc(basis)}</p>{photo_html}
<img src="data:image/jpeg;base64,{img_b64}">
<h2>Measurements (estimates)</h2>{table.to_html(index=False, escape=True)}
{defects_html}
<p class="note">All sizes are estimates from one photo. "Printed marker" sizes are measured on
the wall the marker is taped to; "Known size" sizes are scaled from one entered measurement and
ignore camera angle, so they are rougher. Verify with a tape measure before ordering or approving
work. AI-flagged items are for review by a qualified person.</p>
</body></html>"""


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.header("Settings")
unit = st.sidebar.selectbox("Units", ["in", "ft", "cm", "m"], index=0)
run_defects = st.sidebar.checkbox("Also check for defects (slower)", value=False)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
st.title("🏗️ Door & window measurements")
st.markdown(
    "1. Tape the printed **marker sheet** flat (all 4 corners) on the same wall as the door or "
    "window, right beside it, or on the door itself. Not on a side wall.\n"
    "2. Stand back so the whole opening and the marker are in the photo, and shoot as "
    "straight on as you can.\n"
    "3. Upload the photo and tap **Measure**."
)

st.download_button(
    "Get the marker sheet (PDF, print at 100%)", marker_pdf(), file_name="scale-marker.pdf",
    mime="application/pdf",
)
marker_size = st.number_input(
    "Black square on your printout, measured with a tape (in)", min_value=1.0, max_value=20.0,
    value=meas.MARKER_SIZE_IN, step=0.125, format="%.3f",
    help="It should be 7 in, but many printers shrink the page to fit (often to about "
         "6 5/8 in). Every size the app reports scales with this number, so measure it once.",
)

with st.expander("Forgot the marker? Enter one size you know"):
    st.caption(
        "Measure one door or window with a tape and enter it here. If no marker is found, "
        "every other opening is scaled from this. It's rougher than the marker."
    )
    k1, k2 = st.columns(2)
    known_dim = k1.radio("Which dimension", ["width", "height"], horizontal=True)
    known_value = k2.number_input(f"Real {known_dim} ({unit})", min_value=0.0, value=0.0,
                                  step=0.5)

uploaded = st.file_uploader("Site photo", type=["jpg", "jpeg", "png"])
notes = st.text_area("Notes (optional)", placeholder="e.g. 123 Oak St, master bedroom, east wall")

if not uploaded:
    st.info("Upload a photo to begin.")
    st.stop()

image_pil = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
image_bgr = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
file_key = f"{uploaded.name}-{uploaded.size}"

if st.button("Measure", type="primary", width="stretch"):
    st.session_state.pop("result", None)
    try:
        marker_corners = meas.find_marker(image_bgr)
        with st.spinner("Finding doors and windows (about 20 to 40 seconds)..."):
            scan = ai_backend.detect_openings(image_bgr)
        review, review_error = None, None
        if run_defects:
            with st.spinner("Checking for defects..."):
                try:
                    from defects import review_defects

                    review = review_defects(image_bgr, scan["openings"], None, notes)
                except Exception as e:  # keep the measurements even if review fails
                    review_error = str(e)
        st.session_state["result"] = {
            "key": file_key,
            "scan": scan,
            "marker": marker_corners,
            "review": review,
            "review_error": review_error,
        }
    except Exception as e:
        st.error(f"Measurement failed: {e}")

result = st.session_state.get("result")
if not result or result["key"] != file_key:
    st.image(image_pil, caption="Uploaded photo", width="stretch")
    st.stop()

openings = result["scan"]["openings"]
marker_corners = result["marker"]
photo_notes = result["scan"]["photo_notes"]

# ---------------------------- Scale ----------------------------------------
inches_per_px = None
if marker_corners is not None:
    basis = f"printed marker ({marker_size:g} in square)"
    st.success("Marker found. Openings on the marker's wall are measured from it.")
    if meas.marker_side_px(marker_corners) < meas.MIN_MARKER_PX:
        st.warning("The marker is very small in this photo. Step closer for better accuracy.")
else:
    basis = "no scale reference"
    if openings and known_value > 0:
        ref_id = st.selectbox(
            f"No marker found. Which opening is {known_value:g} {unit} {known_dim}?",
            [o["id"] for o in openings],
            format_func=lambda i: next(
                f"#{o['id']} {o['label']}: {o['description']}" for o in openings if o["id"] == i
            ),
        )
        ref = next(o for o in openings if o["id"] == ref_id)
        inches_per_px = meas.scale_from_reference(ref, known_dim, known_value, unit)
        basis = f"#{ref_id} {ref['label']} {known_dim} = {known_value:g} {unit} (entered, rough)"
    else:
        st.warning(
            "No marker found in this photo. If it's in the shot, make sure it's taped flat "
            "(not curling) and faces the camera on the door's wall. Or open **Forgot the marker?** above and enter one "
            "real size to get rough measurements, or retake the photo with the marker."
        )

rows = meas.measure(openings, unit, marker_corners=marker_corners, marker_size_in=marker_size,
                    inches_per_px=inches_per_px)
annotated_rgb = cv2.cvtColor(draw_annotations(image_bgr, rows, marker_corners), cv2.COLOR_BGR2RGB)

# ---------------------------- Results --------------------------------------
st.image(annotated_rgb, caption="Green = measured, orange = found but not measured, "
         "blue = marker", width="stretch")
st.subheader(f"Doors and windows ({len(rows)})")
table = openings_table(rows)
for r in rows:
    with st.container(border=True):
        if r["width_in"] is not None:
            st.markdown(f"**#{r['id']} {r['label'].capitalize()}: {r['width_est']} wide x "
                        f"{r['height_est']} tall** (estimate)")
            st.caption(f"{r['description']} · scaled by {r['method'].lower()} · "
                       f"AI corner confidence {r['confidence']}"
                       + (f" · {r['note']}" if r["note"] else ""))
        else:
            st.markdown(f"**#{r['id']} {r['label'].capitalize()}: not measured**")
            st.caption(f"{r['description']} · {r['note']}")
if not rows:
    st.info("No doors or windows were found. Try a photo that shows the whole opening.")
st.caption(
    "Sizes are estimates, rounded to the nearest half inch. Verify with a tape measure "
    "before ordering or approving work."
)
if photo_notes:
    st.caption(f"Photo notes: {photo_notes}")

review = result["review"]
if result["review_error"]:
    st.error(f"Defect check failed: {result['review_error']}")
elif review is not None:
    st.subheader("Defects")
    st.write(review.summary)
    if not review.defects:
        st.success("No visible defects flagged.")
    order = {"high": 0, "medium": 1, "low": 2}
    for d in sorted(review.defects, key=lambda d: order[d.severity]):
        with st.container(border=True):
            st.markdown(
                f"<span style='background:{SEVERITY_COLORS[d.severity]};color:white;"
                f"padding:2px 8px;border-radius:4px;font-size:0.8em'>{d.severity.upper()}</span> "
                f"**{html.escape(d.title)}**",
                unsafe_allow_html=True,
            )
            st.caption(f"{d.category} · {d.location}")
            st.write(d.description)
            st.markdown(f"**Action:** {d.recommended_action}")

# ---------------------------- Downloads ------------------------------------
st.subheader("Export")
d1, d2 = st.columns(2)
base_name = uploaded.name.rsplit(".", 1)[0]
d1.download_button(
    "Report (HTML, print to PDF)",
    html_report(uploaded.name, annotated_rgb, table, basis, notes, review, photo_notes),
    file_name=f"{base_name}-measurements.html",
    mime="text/html",
)
d2.download_button("Data (CSV)", table.to_csv(index=False),
                   file_name=f"{base_name}-measurements.csv", mime="text/csv")
