#!/usr/bin/env python3
"""A3 Stitcher - join two overlapping A4 scans into one A3 page.

Install:  pip install -r requirements.txt
          (Linux only: sudo apt install python3-tk)
Run:      python a3_stitcher.py [scan1 [scan2]]

1. Open the two scans (images, or a PDF/TIFF holding both pages).
2. Drag a box around the SAME content on each scan: the matching area.
   One box is enough; with no box the whole pages are searched.
3. Click "Stitch", check the join in the result tab, then save.
   "Stretch to join lines" corrects paper that was not flat on the glass.

All positions are handled in millimetres, so the scans may have different
resolutions and the A3 page comes out at true size.
"""
__version__ = "1.0.0"

import copy
import math
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk

Image.MAX_IMAGE_PIXELS = 400_000_000

A4_LONG = 297.0             # mm
A3_LONG, A3_SHORT = 420.0, 297.0
MM_PER_INCH = 25.4
MATCH_DPI = 150             # resolution used to find the alignment
PREVIEW_DPI = 150           # resolution of the result tab
PDF_DPI = 300               # resolution at which PDF pages are read
BLEND_MM = 2.0              # width of the soft transition at the seam
TRIM_BELOW = 0.985          # smaller fits are shrunk instead of trimmed
MIN_INLIERS = 12            # matching points needed to trust an alignment
SURE, PLAUSIBLE = 0.7, 0.45  # agreement needed to accept a match
LOOSE = 0.3                 # below this, the shared ink does not fix the position


class StitchError(Exception):
    """A problem to explain to the user."""


# ---------------------------------------------------------------- loading

class Page:
    """One scan: RGB pixels, resolution, and the matching area (mm)."""

    def __init__(self, img, dpi=None, name=""):
        self.img = img
        self.name = name
        self.box = None     # (x0, y0, x1, y1) in mm
        long_px = max(img.shape[:2])
        # Trust the file's resolution only if it gives roughly an A4 page.
        if dpi and 270 <= long_px / dpi * MM_PER_INCH <= 320:
            self.ppmm = dpi / MM_PER_INCH
        else:
            self.ppmm = long_px / A4_LONG

    @property
    def size_mm(self):
        h, w = self.img.shape[:2]
        return w / self.ppmm, h / self.ppmm

    def rotate(self):
        self.img = np.ascontiguousarray(np.rot90(self.img, -1))
        self.box = None

    def at_dpi(self, dpi):
        """Pixels reduced to about `dpi` (never enlarged), and their px/mm."""
        f = dpi / MM_PER_INCH / self.ppmm
        if f >= 0.95:
            return self.img, self.ppmm
        small = cv2.resize(self.img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        return small, self.ppmm * small.shape[1] / self.img.shape[1]


def _to_rgb(im):
    im = ImageOps.exif_transpose(im)
    if im.mode.startswith("I") or im.mode == "F":     # 16-bit greyscale
        a = np.asarray(im, dtype=np.float32)
        if a.max() > 255:
            a = a / 257
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if "A" in im.getbands() or "transparency" in im.info:
        im = im.convert("RGBA")
        white = Image.new("RGBA", im.size, "white")
        im = Image.alpha_composite(white, im)
    return np.array(im.convert("RGB"))


def page_count(path):
    if Path(path).suffix.lower() == ".pdf":
        import pypdfium2
        pdf = pypdfium2.PdfDocument(str(path))
        try:
            return len(pdf)
        finally:
            pdf.close()
    with Image.open(path) as im:
        return getattr(im, "n_frames", 1)


def load_page(path, index=0):
    path = Path(path)
    name = path.name + (f" (page {index + 1})" if index else "")
    if path.suffix.lower() == ".pdf":
        import pypdfium2
        pdf = pypdfium2.PdfDocument(str(path))
        try:
            im = pdf[index].render(scale=PDF_DPI / 72).to_pil()
        finally:
            pdf.close()
        return Page(_to_rgb(im), PDF_DPI, name)
    with Image.open(path) as im:
        if index:
            im.seek(index)
        dpi = im.info.get("dpi", (None,))[0]
        return Page(_to_rgb(im), float(dpi) if dpi else None, name)


# --------------------------------------------------------------- geometry
# Transforms are 3x3 matrices. The alignment maps mm on scan 2 to mm on scan 1.

def scaling(s):
    return np.diag([s, s, 1.0])


def translation(x, y):
    m = np.eye(3)
    m[:2, 2] = x, y
    return m


def rotation(degrees, cx=0.0, cy=0.0):
    a = math.radians(degrees)
    m = np.eye(3)
    m[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return translation(cx, cy) @ m @ translation(-cx, -cy)


def apply(m, pts):
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    return pts @ m[:2, :2].T + m[:2, 2]


def corners(page):
    w, h = page.size_mm
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=float)


def fit_similarity(src, dst, with_scale):
    """Least-squares rotation + shift (+ scale) taking src to dst."""
    ms, md = src.mean(0), dst.mean(0)
    s, d = src - ms, dst - md
    u, sig, vt = np.linalg.svd(d.T @ s)
    fix = np.diag([1.0, np.sign(np.linalg.det(u @ vt))])
    r = u @ fix @ vt
    k = float((sig * np.diag(fix)).sum() / (s ** 2).sum()) if with_scale else 1.0
    m = np.eye(3)
    m[:2, :2] = k * r
    m[:2, 2] = md - k * r @ ms
    rms = float(np.sqrt(((apply(m, src) - dst) ** 2).sum(1).mean()))
    return m, rms


def overlap_centre(a, b, t):
    """Centre and area (mm, mm2) of the zone covered by both scans."""
    area, poly = cv2.intersectConvexConvex(
        corners(a).astype(np.float32), apply(t, corners(b)).astype(np.float32))
    if area <= 0 or poly is None:
        return None, 0.0
    return poly.reshape(-1, 2).mean(0), float(area)


# --------------------------------------------------------------- matching

def _grey(page, dpi):
    img, ppmm = page.at_dpi(dpi)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), ppmm


def _box_px(box, ppmm, shape):
    h, w = shape
    if box is None:
        return 0, 0, w, h
    x0, y0, x1, y1 = (int(round(v * ppmm)) for v in box)
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def _match_features(ga, sa, boxa, gb, sb, boxb):
    """Align on distinctive points. Returns (transform, points) or None."""
    sift = cv2.SIFT_create(nfeatures=12000, contrastThreshold=0.02)
    found = []
    for g, s, box in ((ga, sa, boxa), (gb, sb, boxb)):
        mask = np.zeros_like(g)
        x0, y0, x1, y1 = _box_px(box, s, g.shape)
        mask[y0:y1, x0:x1] = 255
        kp, des = sift.detectAndCompute(g, mask)
        if des is None or len(kp) < MIN_INLIERS:
            return None
        found.append((np.array([k.pt for k in kp]) / s, des))
    (pa, da), (pb, db) = found
    good = [p[0] for p in cv2.BFMatcher().knnMatch(db, da, k=2)
            if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < MIN_INLIERS:
        return None
    src = pb[[m.queryIdx for m in good]]
    dst = pa[[m.trainIdx for m in good]]
    m, ok = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=0.4,
        maxIters=10000, confidence=0.999)
    if m is None:
        return None
    ok = ok.ravel().astype(bool)
    k = math.hypot(m[0, 0], m[1, 0])
    if ok.sum() < MIN_INLIERS or not 0.8 < k < 1.25:
        return None
    src, dst = src[ok], dst[ok]
    # Two flatbed scans share the same scale: only allow a scale change when
    # the points clearly call for one.
    rigid, e_rigid = fit_similarity(src, dst, False)
    similar, e_similar = fit_similarity(src, dst, True)
    return (rigid if e_rigid < 1.2 * e_similar + 0.02 else similar), int(ok.sum())


def _ink(page, dpi):
    """Map of the ink only: paper shade and shadows near the spine removed.

    Returned at exactly `dpi`, as float32 (0 = paper, 1 = black).
    """
    w, h = page.size_mm
    f = dpi / MM_PER_INCH
    g, _ = _grey(page, dpi)
    g = cv2.resize(g, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    k = 2 * round(2 * f) + 1                    # about 4 mm
    paper = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    paper = cv2.GaussianBlur(paper, (0, 0), k / 3).astype(np.float32)
    ink = 1 - g.astype(np.float32) / np.maximum(paper, 20)
    ink = np.clip(ink - 0.04, 0, 1)             # drop paper grain
    return cv2.GaussianBlur(ink, (0, 0), 0.35 * f)


def _box_mask(page, shape, f):
    mask = np.zeros(shape, np.float32)
    x0, y0, x1, y1 = _box_px(page.box, f, shape)
    if page.box is None:                        # scan borders are often dirty
        m = round(2 * f)
        x0, y0, x1, y1 = m, m, x1 - m, y1 - m
    mask[y0:y1, x0:x1] = 1
    return mask


def _slide(a, b):
    """Slide scan 2 over scan 1, trying small tilts and upside down.

    Correlates the ink inside the matching areas at every offset and returns
    the most promising transforms.
    """
    dpi = 60 if a.box or b.box else 40
    f = dpi / MM_PER_INCH
    ia, ib = _ink(a, dpi), _ink(b, dpi)
    ma, mb = _box_mask(a, ia.shape, f), _box_mask(b, ib.shape, f)
    side = math.ceil(math.hypot(*ib.shape))     # room for the turned scan
    shape = [cv2.getOptimalDFTSize(n + side) for n in ia.shape]

    def fft(x):
        return np.fft.rfft2(x, shape)
    fa, fma, faa = fft(ia * ma), fft(ma), fft(ia * ia * ma)
    if a.box or b.box:
        least = 0.4 * min(ma.sum(), mb.sum())
    else:
        least = 0.025 * min(ma.sum(), mb.sum())

    found = []
    for angle in [base + d for base in (0, 180) for d in (-1.6, -.8, 0, .8, 1.6)]:
        turn = translation(side / 2, side / 2) @ rotation(angle) @ translation(
            -ib.shape[1] / 2, -ib.shape[0] / 2)
        rb = cv2.warpAffine(ib, turn[:2], (side, side))
        rm = cv2.warpAffine(mb, turn[:2], (side, side), flags=cv2.INTER_NEAREST)
        cb, cmb, cbb = (np.conj(fft(x)) for x in (rb * rm, rm, rb * rb * rm))

        def corr(p, q):
            return np.fft.irfft2(p * q, shape)
        n = np.maximum(corr(fma, cmb), 1)
        sa, sb = corr(fa, cmb), corr(fma, cb)
        va = corr(faa, cmb) - sa * sa / n
        vb = corr(fma, cbb) - sb * sb / n
        floor = 1e-4 * n                        # blank against blank: no score
        r = (corr(fa, cb) - sa * sb / n) / np.sqrt(
            np.maximum(va, floor) * np.maximum(vb, floor))
        r = np.where(n >= least, r, 0)
        rank = r * (n / n.max()) ** 0.15        # prefer the larger overlap a bit
        for _ in range(6):
            y, x = np.unravel_index(np.argmax(rank), rank.shape)
            if r[y, x] < 0.2:
                break
            dy = y - shape[0] if y >= ia.shape[0] else y
            dx = x - shape[1] if x >= ia.shape[1] else x
            t = scaling(1 / f) @ translation(dx, dy) @ turn @ scaling(f)
            found.append(t)
            k = round(4 * f)
            rank[max(0, y - k):y + k + 1, max(0, x - k):x + k + 1] = 0
    return found


def _refine(a, b, t):
    """Fine-align scan 2 on the ink of the whole overlap (shift and tilt)."""
    for dpi in (50, 100):
        f = dpi / MM_PER_INCH
        ia, ib = _ink(a, dpi), _ink(b, dpi)
        # Crop to the overlap; findTransformECC wants scan 1 px -> scan 2 px.
        poly = apply(t, corners(b))
        x0, y0 = np.maximum(np.floor(poly.min(0) * f), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(poly.max(0) * f), ia.shape[::-1]).astype(int)
        if min(x1 - x0, y1 - y0) < 8:
            return t
        turned = abs(np.arctan2(t[1, 0], t[0, 0])) > math.pi / 2
        flip = rotation(180, *(corners(b).mean(0))) if turned else np.eye(3)
        if turned:                              # ECC needs a small angle
            ib = np.ascontiguousarray(ib[::-1, ::-1])
        inv = scaling(f) @ np.linalg.inv(t @ flip) @ scaling(1 / f) @ translation(x0, y0)
        m = inv[:2].astype(np.float32)
        try:
            _, m = cv2.findTransformECC(
                ia[y0:y1, x0:x1], ib, m, cv2.MOTION_EUCLIDEAN,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 80, 1e-6),
                np.full(ib.shape, 255, np.uint8), 5)
        except cv2.error:                       # did not converge
            return t
        inv = np.vstack([m, [0, 0, 1]]) @ translation(-x0, -y0)
        new = scaling(1 / f) @ np.linalg.inv(inv) @ scaling(f) @ flip
        moved = np.abs(apply(new, corners(b)) - apply(t, corners(b))).max()
        if moved > 12:                          # wandered off (mm)
            return t
        t = new
    return t


def compare(a, b, t, bend=None):
    """Compare the ink where the scans overlap.

    Returns (agreement, hold). Agreement goes from 0 to 1, None if there is
    nothing to compare. Hold tells how firmly the shared ink fixes the position:
    near 0 when it is a single line, along which the pages could slide freely.
    """
    f = 60 / MM_PER_INCH
    ia, ib = _ink(a, 60), _ink(b, 60)
    size = ia.shape[1], ia.shape[0]
    full = np.full(ib.shape, 255, np.uint8)
    wb, mask = (draw(x, f, scaling(1 / f), size, t, bend, 2, cv2.INTER_LINEAR)
                for x in (ib, full))
    if bend is not None:
        ia = draw(ia, f, scaling(1 / f), size, np.eye(3), bend, 1, cv2.INTER_LINEAR,
                  cv2.BORDER_REPLICATE)
    mask[[0, -1]] = 0
    mask[:, [0, -1]] = 0
    k = round(1.5 * f)
    inner = cv2.erode(mask, np.ones((2 * k + 1, 2 * k + 1), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0) == 255
    if inner.sum() < 500:
        return None, 0.0
    x, y = ia[inner], wb[inner]
    if x.std() < 0.01 or y.std() < 0.01:        # blank paper
        return None, 0.0
    gy, gx = np.gradient(np.minimum(ia, wb))
    gx, gy = gx[inner], gy[inner]
    hold = np.linalg.eigvalsh([[gx @ gx, gx @ gy], [gx @ gy, gy @ gy]])[0]
    return max(0.0, float(np.corrcoef(x, y)[0, 1])), max(0.0, float(hold))


def agreement(a, b, t, bend=None):
    return compare(a, b, t, bend)[0]


def _merit(a, b, t):
    """Score used to choose between candidate positions."""
    score, hold = compare(a, b, t)
    return (score or 0) * hold / (hold + LOOSE / 2)


def align(a, b):
    """Find the transform from scan 2 to scan 1. Returns (transform, note)."""
    ga, sa = _grey(a, MATCH_DPI)
    gb, sb = _grey(b, MATCH_DPI)
    hit = _match_features(ga, sa, a.box, gb, sb, b.box)
    if hit:
        score, hold = compare(a, b, hit[0])
        if (score or 0) >= SURE and hold >= LOOSE:
            return hit[0], f"{hit[1]} matching points"
    # Little or blurred detail: compare the drawings themselves.
    tries = sorted(_slide(a, b), key=lambda t: -_merit(a, b, t))[:10]
    tries = [_refine(a, b, t) for t in ([hit[0]] if hit else []) + tries]
    tries = [(_merit(a, b, t), t) for t in tries]
    merit, best = max(tries, key=lambda c: c[0], default=(0, None))
    score, hold = compare(a, b, best) if best is not None else (0, 0)
    if (score or 0) >= PLAUSIBLE:
        middle = corners(b).mean(0)
        rival = any(m > merit - 0.05 and np.hypot(
            *(apply(t, middle) - apply(best, middle))[0]) > 5 for m, t in tries)
        note = "matched on the drawing"
        if hold < LOOSE:
            note += " (CHECK THE JOIN: too little shared detail to be sure)"
        elif rival:
            note += " (CHECK THE JOIN: another position fits almost as well)"
        return best, note
    raise StitchError(
        "No reliable match was found.\n\nDraw a box around the same content on "
        "both scans, choosing a zone with text or drawing rather than blank paper.")


def rough_placement(a, b):
    """Starting point for manual positioning."""
    if a.box and b.box:
        ca = np.array([a.box[0] + a.box[2], a.box[1] + a.box[3]]) / 2
        cb = np.array([b.box[0] + b.box[2], b.box[1] + b.box[3]]) / 2
        return translation(*(ca - cb))
    w, h = a.size_mm
    return translation(w, 0) if h >= w else translation(0, h)


# --------------------------------------------------------------- stretching
# Paper that is lifted off the glass comes out slightly shrunk or shifted, and
# not evenly, so lines can miss each other at the join even when the pages are
# well placed. A Bend holds the offset left between the scans all along the
# join. The page that shrank is stretched by that amount at the join, fading
# to nothing at its far edge so that straight lines stay straight.

class Bend:
    def __init__(self, a, b, t):
        centre, _ = overlap_centre(a, b, t)
        ca = corners(a).mean(0)
        cb = apply(t, corners(b)).mean(0)
        across = ca - cb                        # from scan 2 towards scan 1
        across = across / max(np.hypot(*across), 1e-6)
        along = np.array([-across[1], across[0]])
        self.axes = np.array([along, across])
        self.origin = centre
        pa = (corners(a) - centre) @ self.axes.T
        pb = (apply(t, corners(b)) - centre) @ self.axes.T
        self.far_a = max(1.0, pa[:, 1].max())
        self.far_b = max(1.0, -pb[:, 1].min())
        lo = max(pa[:, 0].min(), pb[:, 0].min())
        hi = min(pa[:, 0].max(), pb[:, 0].max())
        n = max(4, round((hi - lo) / 12) + 1)
        self.knots = np.linspace(lo, hi, n)     # positions along the join (mm)
        self.offset = np.zeros((n, 2))          # (along, across) in mm
        self.extra = 0.0                        # lengthening of scan 2, by hand

    @property
    def share_a(self):
        """Part of the correction given to scan 1: the shrunken page gets it."""
        slope = np.polyfit(self.knots, self.offset[:, 0], 1)[0]
        grown = slope * (self.knots[-1] - self.knots[0])
        return float(np.clip(0.5 + grown, 0, 1))

    @property
    def largest(self):
        return float(np.hypot(*self.offset.T).max())

    def shift(self, pts, scan):
        """Displacement (mm) to add to points when reading scan 1 or 2."""
        q = (pts - self.origin) @ self.axes.T
        along, across = q[..., 0], q[..., 1]
        d = np.stack([np.interp(along, self.knots, self.offset[:, i])
                      for i in (0, 1)], axis=-1)
        if scan == 1:
            fade = np.clip(1 - across / self.far_a, 0, 1)
            d = -self.share_a * d
        else:
            fade = np.clip(1 + across / self.far_b, 0, 1)
            d = (1 - self.share_a) * d
            d[..., 0] -= self.extra * along / (self.knots[-1] - self.knots[0])
        return (d * fade[..., None]) @ self.axes


def measure_bend(a, b, t):
    """Follow the lines crossing the join and measure how far apart they are."""
    bend = Bend(a, b, t)
    dpi = 120
    f = dpi / MM_PER_INCH
    ia, ib = _ink(a, dpi), _ink(b, dpi)
    step = 0.2                                  # mm between samples
    along = np.arange(bend.knots[0] + 1, bend.knots[-1] - 1, step)
    across = np.arange(-10, 10 + step / 2, step)
    grid = np.stack(np.meshgrid(along, across, indexing="ij"), axis=-1)
    inv = np.linalg.inv(t)

    def sample(ink, pts, m):
        p = (pts @ m[:2, :2].T + m[:2, 2]) * f
        return cv2.remap(ink, p.astype(np.float32), None, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    base = bend.origin + grid @ bend.axes
    sa = sample(ia, base, np.eye(3))
    margin = round(1 / step)
    ka = np.arange(len(bend.knots))
    hat = np.stack([np.interp(along, bend.knots, row)
                    for row in np.eye(len(ka))], axis=1)
    bendy = np.diff(np.eye(len(ka)), 2, axis=0)
    slope = np.diff(np.eye(len(ka)), 1, axis=0)
    # Without lines to follow, keep the neighbouring value rather than guess.
    # Sideways offsets are held much more firmly: they would bend straight lines.
    unit = np.eye(len(ka))
    firm = np.zeros((2 * len(ka),) * 2)
    firm[:len(ka), :len(ka)] = 0.3 * bendy.T @ bendy + 0.1 * slope.T @ slope + 1e-3 * unit
    firm[len(ka):, len(ka):] = 20 * slope.T @ slope + 0.05 * unit

    def solve(offset, blur, rounds):
        """Gauss-Newton: move scan 2 until its lines sit on those of scan 1."""
        n = len(ka)
        for _ in range(rounds):
            sb = sample(ib, base + (hat @ offset)[:, None, :] @ bend.axes, inv)
            ok = ((sa >= 0) & (sb >= 0)).astype(np.uint8)
            ok = cv2.erode(ok, np.ones((2 * margin + 1,) * 2, np.uint8),
                           borderType=cv2.BORDER_CONSTANT, borderValue=0)
            ga = cv2.GaussianBlur(np.maximum(sa, 0), (0, 0), blur / step)
            gb = cv2.GaussianBlur(np.maximum(sb, 0), (0, 0), blur / step)
            g0, g1 = np.gradient(gb, step)
            diff = (ga - gb) * ok
            sums = [(x * y * ok).sum(1) for x, y in
                    ((g0, g0), (g0, g1), (g1, g1), (g0, diff), (g1, diff))]
            jj = [hat.T @ (v[:, None] * hat) for v in sums[:3]]
            full = np.block([[jj[0], jj[1]], [jj[1], jj[2]]])
            weight = 0.05 * max(np.trace(full) / (2 * n), 1e-9)
            reg = weight * firm
            right = np.concatenate([hat.T @ sums[3], hat.T @ sums[4]])
            move = np.linalg.solve(full + reg, right - reg @ offset.T.ravel())
            move = np.clip(move.reshape(2, n).T, -blur, blur)
            offset = np.clip(offset + move, -8, 8)
            if np.abs(move).max() < 0.01:
                break
        return offset

    def quality(offset):
        bend.offset = offset
        return agreement(a, b, t, bend) or 0

    offset = np.zeros((len(ka), 2))
    best, best_score = offset, quality(offset)
    for blur, rounds in ((2.5, 15), (1.2, 15), (0.6, 15), (0.3, 15)):
        offset = solve(offset, blur, rounds)
        score = quality(offset)
        if score > best_score:
            best, best_score = offset, score
    bend.offset = best
    return bend


def draw(img, ppmm, to_a, size, page_to_a, bend, scan, flags, border=None):
    """Render one scan. `to_a` takes output pixels to mm on scan 1."""
    m = scaling(ppmm) @ np.linalg.inv(page_to_a)
    border = cv2.BORDER_CONSTANT if border is None else border
    if bend is None:
        return cv2.warpAffine(img, (m @ to_a)[:2], size, borderMode=border,
                              flags=flags | cv2.WARP_INVERSE_MAP)
    # The displacement is smooth: compute it on a coarse grid, then enlarge.
    w, h = size
    step = 16
    gx, gy = np.meshgrid(np.arange(0, w + step, step), np.arange(0, h + step, step))
    pts = np.stack([gx, gy], -1) @ to_a[:2, :2].T + to_a[:2, 2]
    coarse = ((pts + bend.shift(pts, scan)) @ m[:2, :2].T + m[:2, 2])
    out = np.empty((h, w) + img.shape[2:], img.dtype)
    xs = np.arange(w)
    ix, fx = xs // step, (xs % step / step)[:, None]
    for y0 in range(0, h, 512):
        ys = np.arange(y0, min(y0 + 512, h))
        iy, fy = ys // step, (ys % step / step)[:, None, None]
        rows = coarse[iy] * (1 - fy) + coarse[iy + 1] * fy
        full = rows[:, ix] * (1 - fx) + rows[:, ix + 1] * fx
        out[ys[0]:ys[-1] + 1] = cv2.remap(img, full.astype(np.float32), None, flags,
                                          borderMode=border)
    return out


# --------------------------------------------------------------- A3 output

def clean_paper(img, ppmm):
    """Whiten the paper: removes shadows and folds, keeps ink and thin colour."""
    f = 40 / MM_PER_INCH / ppmm
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    k = 2 * round(3 * 40 / MM_PER_INCH) + 1     # about 6 mm
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    paper = np.maximum(cv2.GaussianBlur(paper, (0, 0), k / 4), 60)
    paper = cv2.resize(paper, img.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    return cv2.divide(img, paper, scale=262)    # a little above 255: pure white


def compose(a, b, t, dpi, fill=False, even_out=True, clean=False, turns=0,
            bend=None):
    """Draw both scans on a white A3 page. Returns (RGB image, scale used)."""
    turn = rotation(90 * turns)
    ta, tb = turn, turn @ t
    pts = np.vstack([apply(ta, corners(a)), apply(tb, corners(b))])
    lo, hi = pts.min(0), pts.max(0)
    w, h = hi - lo
    pw, ph = (A3_LONG, A3_SHORT) if w >= h else (A3_SHORT, A3_LONG)
    fit = min(pw / w, ph / h)
    if fill:
        scale = fit
    else:       # true size; an overhang of a few mm is scanner margin, trim it
        scale = 1.0 if fit >= TRIM_BELOW else fit
    place = (translation(pw / 2, ph / 2) @ scaling(scale)
             @ translation(*(-(lo + hi) / 2)))
    ppmm = dpi / MM_PER_INCH
    size = round(pw * ppmm), round(ph * ppmm)

    layers = []
    to_a = np.linalg.inv(scaling(ppmm) @ place @ turn)
    for scan, page, m in ((1, a, np.eye(3)), (2, b, t)):
        img, s = page.at_dpi(dpi)
        if clean:
            img = clean_paper(img, s)
        warped = draw(img, s, to_a, size, m, bend, scan, cv2.INTER_CUBIC,
                      cv2.BORDER_REPLICATE)
        inside = draw(np.full(img.shape[:2], 255, np.uint8), s, to_a, size, m, bend,
                      scan, cv2.INTER_NEAREST) > 0
        layers.append((warped, inside))
    (wa, ia), (wb, ib) = layers

    both = ia & ib
    if even_out and both.any():
        pa, pb = wa[both][::37], wb[both][::37]
        paper = (pa.min(1) > 128) & (pb.min(1) > 128)
        if paper.sum() > 100:
            gain = np.median(pa[paper], 0) / np.median(pb[paper], 0)
            gain = np.clip(gain, 0.8, 1.25)
            ramp = np.arange(256)[:, None] * gain[None]
            lut = np.clip(ramp, 0, 255).round().astype(np.uint8)
            wb = cv2.LUT(wb, lut.reshape(1, 256, 3))

    out = np.full_like(wa, 255)
    out[ib] = wb[ib]
    out[ia & ~ib] = wa[ia & ~ib]

    # In the overlap: a straight seam through its middle, blended over BLEND_MM.
    centre, _ = overlap_centre(a, b, t)
    if centre is not None and both.any():
        to_px = scaling(ppmm) @ place
        c = apply(to_px @ turn, centre)[0]
        ca = apply(to_px @ ta, corners(a).mean(0))[0]
        cb = apply(to_px @ tb, corners(b).mean(0))[0]
        d = ca - cb
        length = np.hypot(*d)
        d = d / length if length > 1 else np.array([1.0, 0.0])
        width = BLEND_MM * ppmm
        xs = np.arange(size[0], dtype=np.float32)
        for y0 in range(0, size[1], 512):
            rows = slice(y0, min(y0 + 512, size[1]))
            ys = np.arange(rows.start, rows.stop, dtype=np.float32)[:, None]
            weight = 0.5 + ((xs - c[0]) * d[0] + (ys - c[1]) * d[1]) / width
            zone = both[rows]
            only_a = zone & (weight >= 1)
            out[rows][only_a] = wa[rows][only_a]
            mix = zone & (weight > 0) & (weight < 1)
            k = weight[mix][:, None]
            out[rows][mix] = np.round(
                k * wa[rows][mix] + (1 - k) * wb[rows][mix]).astype(np.uint8)
    return out, scale


def save_image(img, path, dpi):
    im = Image.fromarray(img)
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        im.save(path, resolution=dpi, quality=92)
    elif ext in (".jpg", ".jpeg"):
        im.save(path, dpi=(dpi, dpi), quality=92, subsampling=0)
    elif ext in (".tif", ".tiff"):
        im.save(path, dpi=(dpi, dpi), compression="tiff_lzw")
    elif ext == ".png":
        im.save(path, dpi=(dpi, dpi))
    else:
        raise StitchError("Please use a name ending in .pdf, .png, .tif or .jpg.")


# --------------------------------------------------------------- interface

class ImageView(tk.Canvas):
    """Image with wheel zoom, right-drag pan, and optional box drawing."""

    def __init__(self, master, hint, on_box=None):
        super().__init__(master, bg="#5b6168", highlightthickness=0,
                         cursor="crosshair" if on_box else "fleur")
        self.hint, self.on_box = hint, on_box
        self.img = self.box = self.photo = self._start = self._pending = None
        self.zoom, self.ox, self.oy, self.fitted = 1.0, 0.0, 0.0, True
        self.bind("<Configure>", lambda e: self.fit() if self.fitted else self.redraw())
        self.bind("<MouseWheel>", lambda e: self._wheel(e, e.delta > 0))
        self.bind("<Button-4>", lambda e: self._wheel(e, True))
        self.bind("<Button-5>", lambda e: self._wheel(e, False))
        self.bind("<Double-Button-1>", lambda e: self.fit())
        for b in (2, 3) if on_box else (1, 2, 3):
            self.bind(f"<ButtonPress-{b}>", self._pan_start)
            self.bind(f"<B{b}-Motion>", self._pan)
        if on_box:
            self.bind("<ButtonPress-1>", self._box_start)
            self.bind("<B1-Motion>", self._box_drag)
            self.bind("<ButtonRelease-1>", self._box_end)

    def show(self, img, box=None, keep_view=False):
        same = (self.img is not None and img is not None
                and self.img.shape == img.shape)
        self.img, self.box = img, box
        if keep_view and same:
            self.redraw()
        else:
            self.fit()

    def fit(self):
        self.fitted = True
        if self.img is not None:
            h, w = self.img.shape[:2]
            cw, ch = self.winfo_width(), self.winfo_height()
            self.zoom = max(1e-3, min((cw - 16) / w, (ch - 16) / h))
            self.ox, self.oy = (cw - w * self.zoom) / 2, (ch - h * self.zoom) / 2
        self.redraw()

    def redraw(self):
        if self._pending is None:
            self._pending = self.after_idle(self._draw)

    def _draw(self):
        self._pending = None
        self.delete("all")
        cw, ch = self.winfo_width(), self.winfo_height()
        if self.img is None:
            self.create_text(cw / 2, ch / 2, text=self.hint, fill="white",
                             justify="center", width=max(100, cw - 40))
            return
        h, w = self.img.shape[:2]
        z = self.zoom
        x0, y0 = max(0, int(-self.ox / z)), max(0, int(-self.oy / z))
        x1 = min(w, math.ceil((cw - self.ox) / z))
        y1 = min(h, math.ceil((ch - self.oy) / z))
        if x1 <= x0 or y1 <= y0:
            return
        size = max(1, round((x1 - x0) * z)), max(1, round((y1 - y0) * z))
        view = cv2.resize(self.img[y0:y1, x0:x1], size,
                          interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR)
        self.photo = ImageTk.PhotoImage(Image.fromarray(view))
        self.create_image(self.ox + x0 * z, self.oy + y0 * z,
                          image=self.photo, anchor="nw")
        if self.box:
            bx = [v * z + (self.oy if i % 2 else self.ox)
                  for i, v in enumerate(self.box)]
            self.create_rectangle(*bx, outline="#e4002b", width=2)
            self.create_text(bx[0] + 4, bx[1] - 9, text="matching area",
                             fill="#e4002b", anchor="w")

    def _wheel(self, e, closer):
        if self.img is None:
            return
        f = 1.25 if closer else 0.8
        if not 0.02 < self.zoom * f < 12:
            return
        self.ox, self.oy = e.x - (e.x - self.ox) * f, e.y - (e.y - self.oy) * f
        self.zoom *= f
        self.fitted = False
        self.redraw()

    def _pan_start(self, e):
        self._start = e.x - self.ox, e.y - self.oy

    def _pan(self, e):
        if self.img is not None and self._start:
            self.ox, self.oy = e.x - self._start[0], e.y - self._start[1]
            self.fitted = False
            self.redraw()

    def _pixel(self, e):
        h, w = self.img.shape[:2]
        return (min(max((e.x - self.ox) / self.zoom, 0), w),
                min(max((e.y - self.oy) / self.zoom, 0), h))

    def _box_start(self, e):
        self._start = self._pixel(e) if self.img is not None else None

    def _box_drag(self, e):
        if self._start:
            x, y = self._pixel(e)
            sx, sy = self._start
            self.box = min(x, sx), min(y, sy), max(x, sx), max(y, sy)
            self.redraw()

    def _box_end(self, e):
        if self._start and self.box:
            x0, y0, x1, y1 = self.box
            if min(x1 - x0, y1 - y0) * self.zoom < 8:     # a click, not a box
                self.box = None
                self.redraw()
            self.on_box(self.box)
        self._start = None


class App(tk.Tk):
    TYPES = [("Scans", "*.pdf *.png *.jpg *.jpeg *.tif *.tiff *.bmp"),
             ("All files", "*.*")]

    def __init__(self, files=()):
        super().__init__()
        self.title("A3 Stitcher")
        self.geometry("1200x820")
        self.minsize(900, 600)
        self.pages = [None, None]
        self.base = None            # alignment before fine-tuning
        self.note = ""
        self.bend = None            # stretch measured along the join
        self.turns = 0
        self.busy = False
        self.rerun = False
        self._timer = None
        self.results = queue.Queue()
        self._build()
        self.report_callback_exception = self._unexpected
        self._refresh()
        self.after(50, self._poll)
        if files:
            self.after(100, lambda: self.open_files(files))

    # layout

    def _build(self):
        bar = ttk.Frame(self, padding=8)
        bar.pack(fill="x")
        self.b_open = ttk.Button(bar, text="Open scans…", command=self.open_both)
        self.b_clear = ttk.Button(bar, text="Clear areas", command=self.clear_boxes)
        self.b_stitch = ttk.Button(bar, text="Stitch", command=self.stitch)
        self.b_save = ttk.Button(bar, text="Save A3…", command=self.save)
        for b in (self.b_open, self.b_clear, self.b_stitch, self.b_save):
            b.pack(side="left", padx=(0, 6))
        ttk.Label(bar, text="Output dpi").pack(side="left", padx=(12, 4))
        self.dpi = ttk.Combobox(bar, values=(200, 300, 400, 600), width=5,
                                state="readonly")
        self.dpi.set(300)
        self.dpi.pack(side="left")

        status = ttk.Frame(self, padding=(8, 4))
        status.pack(fill="x", side="bottom")
        self.progress = ttk.Progressbar(status, mode="indeterminate", length=120)
        self.progress.pack(side="right")
        self.status = ttk.Label(status)
        self.status.pack(side="left")

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=8)
        scans = ttk.Frame(self.tabs)
        self.tabs.add(scans, text="1. Scans and matching areas")
        scans.rowconfigure(1, weight=1)
        self.views, self.heads, self.pane_buttons = [], [], []
        for i in range(2):
            scans.columnconfigure(i, weight=1, uniform="scan")
            head = ttk.Frame(scans, padding=4)
            head.grid(row=0, column=i, sticky="ew")
            b1 = ttk.Button(head, text="Open…", command=lambda i=i: self.open_one(i))
            b2 = ttk.Button(head, text="Rotate 90°", command=lambda i=i: self.rotate(i))
            b1.pack(side="left")
            b2.pack(side="left", padx=4)
            label = ttk.Label(head)
            label.pack(side="left", padx=4)
            view = ImageView(scans, f"Scan {i + 1}\n\nOpen a scan, then drag a box "
                             "around content that appears on both scans.",
                             on_box=lambda box, i=i: self.set_box(i, box))
            view.grid(row=1, column=i, sticky="nsew", padx=2, pady=2)
            self.views.append(view)
            self.heads.append(label)
            self.pane_buttons.append((b1, b2))

        result = ttk.Frame(self.tabs)
        self.tabs.add(result, text="2. A3 result")
        tune = ttk.Frame(result, padding=4)
        tune.pack(fill="x")
        ttk.Label(tune, text="Fine-tune scan 2:").pack(side="left")
        self.tune = []
        for text, step, limit in (("right (mm)", 0.1, 500), ("down (mm)", 0.1, 500),
                                  ("turn (°)", 0.05, 180), ("stretch (mm)", 0.1, 20)):
            ttk.Label(tune, text=text).pack(side="left", padx=(10, 3))
            var = tk.StringVar(value="0")
            ttk.Spinbox(tune, textvariable=var, from_=-limit, to=limit, width=7,
                        increment=step, format="%.2f").pack(side="left")
            var.trace_add("write", lambda *_: self.schedule())
            self.tune.append(var)
        self.b_turn = ttk.Button(tune, text="Rotate result 90°", command=self.turn)
        self.b_turn.pack(side="left", padx=12)
        options = ttk.Frame(result, padding=(4, 0, 4, 4))
        options.pack(fill="x")
        self.flex = tk.BooleanVar(value=True)
        ttk.Checkbutton(options, text="Stretch to join lines", variable=self.flex,
                        command=self.schedule).pack(side="left", padx=(0, 12))
        self.fill = tk.BooleanVar(value=False)
        self.even = tk.BooleanVar(value=True)
        ttk.Checkbutton(options, text="Fill A3", variable=self.fill,
                        command=self.schedule).pack(side="left", padx=4)
        ttk.Checkbutton(options, text="Even brightness", variable=self.even,
                        command=self.schedule).pack(side="left", padx=4)
        self.clean = tk.BooleanVar(value=False)
        ttk.Checkbutton(options, text="Remove shadows", variable=self.clean,
                        command=self.schedule).pack(side="left", padx=4)
        self.result = ImageView(result, "Click Stitch to see the A3 page here.")
        self.result.pack(fill="both", expand=True, padx=2, pady=2)

    def _refresh(self):
        def state(widget, on):
            widget.state(["!disabled" if on and not self.busy else "disabled"])
        ready = all(self.pages)
        state(self.b_open, True)
        state(self.b_clear, any(p and p.box for p in self.pages))
        state(self.b_stitch, ready)
        state(self.b_save, self.base is not None)
        state(self.b_turn, self.base is not None)
        for page, head, (b1, b2) in zip(self.pages, self.heads, self.pane_buttons):
            state(b1, True)
            state(b2, page is not None)
            head.config(text=page.name if page else "")

    # background work

    def run(self, text, work, done, failed=None):
        self.busy = True
        self.status.config(text=text)
        self.progress.start(12)
        self._refresh()

        def job():
            try:
                self.results.put((done, work()))
            except Exception as e:          # shown to the user by _poll
                self.results.put((failed or self.fail, e))
        threading.Thread(target=job, daemon=True).start()

    def _poll(self):
        try:
            callback, value = self.results.get_nowait()
        except queue.Empty:
            pass
        else:
            self.busy = False
            self.progress.stop()
            self.status.config(text="")
            try:
                callback(value)
            finally:
                self._refresh()
                if self.rerun and not self.busy:
                    self.rerun = False
                    self.schedule()
        self.after(50, self._poll)

    def fail(self, e):
        messagebox.showerror("A3 Stitcher", str(e) or type(e).__name__)

    def _unexpected(self, kind, e, trace):
        import traceback
        traceback.print_exception(kind, e, trace)
        self.fail(e)

    # scans

    def open_both(self):
        files = filedialog.askopenfilenames(
            title="Choose two scans, or one file with two pages", filetypes=self.TYPES)
        if files:
            self.open_files(files)

    def open_files(self, files):
        def work():
            found = [(f, n) for f in files for n in range(page_count(f))]
            return [load_page(*x) for x in found[:2]], len(found)

        def done(value):
            pages, total = value
            if len(pages) == 2:
                self.pages = pages
            else:
                self.pages[0 if self.pages[0] is None or self.pages[1] else 1] = pages[0]
            self.scans_changed()
            if total > 2:
                messagebox.showinfo(
                    "A3 Stitcher", f"{total} pages were selected; the first two were "
                    "opened. Use Open… above a scan to pick another page.")
        self.run("Opening…", work, done)

    def open_one(self, i):
        path = filedialog.askopenfilename(filetypes=self.TYPES)
        if not path:
            return
        try:
            n = page_count(path)
        except Exception as e:
            return self.fail(e)
        index = 1
        if n > 1:
            index = simpledialog.askinteger(
                "Page", f"This file has {n} pages. Which one?", parent=self,
                initialvalue=min(i + 1, n), minvalue=1, maxvalue=n)
            if index is None:
                return

        def done(page):
            self.pages[i] = page
            self.scans_changed()
        self.run("Opening…", lambda: load_page(path, index - 1), done)

    def scans_changed(self):
        self.base = None
        self.turns = 0
        self.result.show(None)
        for page, view in zip(self.pages, self.views):
            if page:
                box = page.box and tuple(v * page.ppmm for v in page.box)
                view.show(page.img, box)
        self.tabs.select(0)
        if all(self.pages):
            self.status.config(text="Drag a box around the same content on each scan, "
                               "then click Stitch.   Wheel: zoom, right-drag: move, "
                               "double-click: fit.")
        self._refresh()

    def rotate(self, i):
        self.pages[i].rotate()
        self.scans_changed()

    def set_box(self, i, box):
        page = self.pages[i]
        page.box = box and tuple(v / page.ppmm for v in box)
        self._refresh()

    def clear_boxes(self):
        for page, view in zip(self.pages, self.views):
            if page:
                page.box = view.box = None
                view.redraw()
        self._refresh()

    # stitching

    def stitch(self):
        a, b = self.pages

        def work():
            t, note = align(a, b)
            return t, note, measure_bend(a, b, t)

        def failed(e):
            if not isinstance(e, StitchError):
                return self.fail(e)
            if messagebox.askyesno("A3 Stitcher", f"{e}\n\nPosition scan 2 by hand "
                                   "instead?"):
                self.placed((rough_placement(a, b), "placed by hand", None))
        self.run("Looking for the match…", work, self.placed, failed)

    def placed(self, value):
        self.base, self.note, self.bend = value
        self.turns = 0
        for var in self.tune:
            var.set("0")
        self.tabs.select(1)
        self.render(keep_view=False)

    def alignment(self):
        try:
            right, down, turn, stretch = (float(v.get().replace(",", ".") or 0)
                                          for v in self.tune)
            if not all(map(math.isfinite, (right, down, turn, stretch))):
                return None
        except ValueError:
            return None             # half-typed number
        # The fields refer to the page as displayed, whatever its rotation.
        shift = apply(rotation(-90 * self.turns), [right, down])[0]
        centre, _ = overlap_centre(*self.pages, self.base)
        if centre is None:
            centre = apply(self.base, corners(self.pages[1]).mean(0))[0]
        t = translation(*shift) @ rotation(turn, *centre) @ self.base
        bend = None
        if self.bend is not None and self.flex.get():
            bend = copy.copy(self.bend)
        if stretch and overlap_centre(*self.pages, t)[0] is not None:
            bend = bend or Bend(*self.pages, t)
            bend.extra = stretch
        return t, bend

    def schedule(self):
        if self._timer:
            self.after_cancel(self._timer)
        self._timer = self.after(250, self.render)

    def turn(self):
        self.turns = (self.turns + 1) % 4
        self.schedule()

    def render(self, keep_view=True):
        self._timer = None
        if self.base is None:
            return
        if self.busy:
            self.rerun = True
            return
        placed = self.alignment()
        if placed is None:
            return
        t, bend = placed
        a, b = self.pages
        options = (self.fill.get(), self.even.get(), self.clean.get(), self.turns)

        def work():
            img, scale = compose(a, b, t, PREVIEW_DPI, *options, bend)
            area = overlap_centre(a, b, t)[1]
            return img, scale, agreement(a, b, t, bend), area

        def done(value):
            img, scale, score, area = value
            self.result.show(img, keep_view=keep_view)
            share = area / min(np.prod(a.size_mm), np.prod(b.size_mm))
            text = [self.note, "true size" if scale == 1 else f"scaled to {scale:.1%}"]
            if bend is not None and bend.largest >= 0.1:
                text.append(f"stretched by up to {bend.largest:.1f} mm")
            if score is not None:
                text.append(f"agreement in overlap {score:.0%}")
            if score is not None and score < PLAUSIBLE:
                text.append("CHECK THE JOIN: the scans differ where they overlap")
            elif share > 0.85:
                text.append("CHECK THE JOIN: the scans overlap almost completely")
            self.status.config(text="   |   ".join(text))
        self.run("Drawing…", work, done)

    def save(self):
        placed = self.alignment()
        if placed is None:
            return self.fail(StitchError("One of the fine-tune values is not a number."))
        t, bend = placed
        path = filedialog.asksaveasfilename(
            defaultextension=".pdf", initialfile="stitched_A3.pdf",
            filetypes=[("PDF", "*.pdf"), ("PNG", "*.png"), ("TIFF", "*.tif"),
                       ("JPEG", "*.jpg")])
        if not path:
            return
        a, b = self.pages
        dpi = int(self.dpi.get())
        options = (self.fill.get(), self.even.get(), self.clean.get(), self.turns)

        def work():
            save_image(compose(a, b, t, dpi, *options, bend)[0], path, dpi)
        self.run("Saving…", work, lambda _: self.status.config(text=f"Saved {path}"))


def self_check():
    """Exercise every bundled library once. Used to test the packaged app."""
    import tempfile
    app = App()
    app.withdraw()
    ImageTk.PhotoImage(Image.new("RGB", (8, 8)), master=app)
    rng = np.random.default_rng(0)
    sheet = np.full((1170, 1500, 3), 250, np.uint8)     # 100 dpi
    for x, y, w, h in rng.integers((0, 0, 10, 10), (1450, 1130, 60, 60), (400, 4)):
        cv2.rectangle(sheet, (int(x), int(y)), (int(x + w), int(y + h)), (30, 30, 30), 2)
    with tempfile.TemporaryDirectory() as folder:
        pages = []
        for i, left in enumerate((0, 1500 - 827)):
            path = str(Path(folder) / f"{i}.pdf")
            save_image(sheet[:, left:left + 827].copy(), path, 100)
            pages.append(load_page(path))
        t, _ = align(*pages)
        wanted = (1500 - 827) / 100 * MM_PER_INCH
        if np.abs(t[:2, 2] - [wanted, 0]).max() > 0.5:
            raise StitchError("The test pages were not joined correctly.")
        bend = measure_bend(*pages, t)
        page, _ = compose(*pages, t, 100, clean=True, bend=bend)
        for ext in ("pdf", "png", "tif", "jpg"):
            save_image(page, str(Path(folder) / f"out.{ext}"), 100)
    app.destroy()


def main():
    if sys.argv[1:] == ["--self-check"]:
        try:
            self_check()
        except Exception:
            import traceback
            if sys.stderr:              # None in the windowed Windows app
                traceback.print_exc()
            sys.exit(1)
        return
    if sys.platform == "win32":             # sharp display on scaled screens
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    App(sys.argv[1:3]).mainloop()


if __name__ == "__main__":
    main()
