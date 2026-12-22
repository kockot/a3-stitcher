"""Draw an invented A3 plan and "scan" it as two overlapping A4 pages.

Run it to recreate scan_left.jpg and scan_right.jpg. The tests use it too.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DPI = 200
PX = DPI / 25.4                 # pixels per mm
WIDTH, HEIGHT = 402.0, 297.0    # mm; leaves an 18 mm overlap
LEFT_OF_SCAN_2 = WIDTH - 210.0


def drawing():
    """The original sheet, as an RGB array."""
    im = Image.new("RGB", (round(WIDTH * PX), round(HEIGHT * PX)), (250, 249, 246))
    d = ImageDraw.Draw(im)

    def box(x0, y0, x1, y1, color=(40, 40, 40), width=3):
        d.rectangle([v * PX for v in (x0, y0, x1, y1)], outline=color, width=width)

    def text(x, y, words, mm=4.0):
        d.text((x * PX, y * PX), words, fill=(35, 35, 35),
               font=ImageFont.load_default(size=mm * PX))

    box(12, 12, WIDTH - 12, HEIGHT - 12)
    text(24, 20, "EXAMPLE HOUSE - GROUND FLOOR", 7)
    rooms = [("Kitchen", 30, 45, 95, 110), ("Living room", 95, 45, 188, 150),
             ("Hall", 188, 45, 215, 190), ("Bedroom", 215, 45, 300, 120),
             ("Study", 215, 120, 300, 190), ("Garage", 30, 110, 95, 190),
             ("Bathroom", 95, 150, 188, 190), ("Terrace", 300, 45, 375, 190)]
    for name, x0, y0, x1, y1 in rooms:
        box(x0, y0, x1, y1)
        box(x0 + 1.5, y0 + 1.5, x1 - 1.5, y1 - 1.5, width=2)
        text(x0 + 4, y0 + 5, name)
        text(x0 + 4, y0 + 11, f"{(x1 - x0) * (y1 - y0) / 100:.1f} m2", 3.2)
    for i in range(12):                                     # stairs
        box(190, 70 + 8 * i, 213, 78 + 8 * i, width=2)
    for i in range(9):                                      # room table
        y = 205 + 8 * i
        d.line([24 * PX, y * PX, 330 * PX, y * PX], fill=(90, 90, 90), width=2)
        if i < 8:
            text(26, y + 2, f"Item {i + 1}", 3.4)
            text(180, y + 2, f"Reference {317 * (i + 3) % 991} / {i * 7 + 2}", 3.4)
    box(340, 205, 380, 275, (180, 40, 40))
    text(344, 210, "SHEET 1", 5)
    return np.array(im)


def scan(sheet, left, tilt=0.0, shrink=0.0, shade=0.0, seed=0):
    """Return (RGB image, function from sheet mm to scan mm).

    `shrink` is how far (mm) the top of the page is pulled down at the inner
    edge, as when the paper is not flat on the glass.
    """
    w, h = 210.0, 297.0
    a = np.radians(tilt)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    mid = np.array([w / 2, h / 2])

    def pull(x, y):
        return shrink * np.clip(x / w, 0, 1) * np.clip(1 - y / 60, 0, 1)

    def to_scan(points):
        q = np.asarray(points, float) - [left, 0]
        q = q + np.stack([0 * q[:, 0], pull(q[:, 0], q[:, 1])], 1)
        return (q - mid) @ rot.T + mid

    gx, gy = np.meshgrid((np.arange(round(w * PX))) / PX, np.arange(round(h * PX)) / PX)
    q = (np.stack([gx, gy], -1) - mid) @ rot + mid
    y = q[..., 1].copy()
    for _ in range(12):                                     # invert the pull
        y = q[..., 1] - pull(q[..., 0], y)
    img = cv2.remap(sheet, ((q[..., 0] + left) * PX).astype(np.float32),
                    (y * PX).astype(np.float32), cv2.INTER_LINEAR,
                    borderValue=(225, 225, 225)).astype(np.float32)
    inner = gx if left == 0 else w - gx
    img *= (1 - shade * np.clip((inner - w + 25) / 25, 0, 1))[..., None]
    img += np.random.default_rng(seed).normal(0, 2.5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), to_scan


def example(**left_options):
    """Both scans with their sheet-to-scan functions."""
    sheet = drawing()
    options = dict(tilt=0.3, shrink=2.0, shade=0.25, seed=1)
    options.update(left_options)
    return (scan(sheet, 0.0, **options),
            scan(sheet, LEFT_OF_SCAN_2, tilt=-0.5, shade=0.25, seed=2))


if __name__ == "__main__":
    here = Path(__file__).parent
    for name, (img, _) in zip(("scan_left", "scan_right"), example()):
        Image.fromarray(img).save(here / f"{name}.jpg", dpi=(DPI, DPI), quality=85)
