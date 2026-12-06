"""Make the printable scale-marker sheet (US Letter PDF, also fits A4)."""

import io

import cv2
from PIL import Image, ImageDraw, ImageFont

import measurements as meas

DPI = 300
PAGE_IN = (8.5, 11.0)


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def marker_sheet_image():
    w, h = int(PAGE_IN[0] * DPI), int(PAGE_IN[1] * DPI)
    page = Image.new("L", (w, h), 255)
    side = int(meas.MARKER_SIZE_IN * DPI)
    dictionary = cv2.aruco.getPredefinedDictionary(meas.MARKER_DICT)
    marker = cv2.aruco.generateImageMarker(dictionary, meas.MARKER_ID, side, borderBits=1)
    left = (w - side) // 2
    top = int(0.9 * DPI)
    page.paste(Image.fromarray(marker), (left, top))

    draw = ImageDraw.Draw(page)
    y = top + side + int(0.35 * DPI)
    lines = [
        (f"Scale marker: the black square is exactly {meas.MARKER_SIZE_IN:g} in "
         f"({meas.MARKER_SIZE_IN * 2.54:.1f} cm) wide.", 54),
        ("Print at 100% / Actual size (turn off 'Fit to page'). Check it with a tape.", 40),
        ("Tape it flat on the same wall as the door or window, then take the photo.", 40),
    ]
    for text, size in lines:
        font = _font(size)
        tw = draw.textlength(text, font=font)
        draw.text(((w - tw) / 2, y), text, fill=0, font=font)
        y += int(size * 1.6)
    return page


def marker_sheet_pdf():
    buf = io.BytesIO()
    marker_sheet_image().save(buf, "PDF", resolution=DPI)
    return buf.getvalue()
