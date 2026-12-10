#!/usr/bin/env python3
"""
Find apples and oranges with classical computer vision only (OpenCV + NumPy).
No detector, no training, CPU only.

Pipeline:  search  -> background-difference mask + connected components
           split   -> distance transform + peak assignment (only for merged blobs)
           describe-> colour (HSV) + shape (circularity, solidity, aspect)
           decide  -> hand-set hue rules (a few lines to retune for a new product)

Usage:
    python find_fruit.py photo.jpg                 # writes photo_labeled.jpg
    python find_fruit.py photo.jpg --features      # print per-blob features (for calibration)
    python find_fruit.py photo.jpg --debug         # also save mask / debug images
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# CLASS RULES: the only thing to retune for a new product.
# Hue is OpenCV scale (0-179), shifted by +10 (mod 180) so red no longer wraps:
#   red -> ~0-18, orange -> ~18-35, yellow -> ~35-45, green -> ~45-95
# Use --features to see the shifted hue of your own fruit, then adjust.
# ----------------------------------------------------------------------------
HUE_SHIFT = 10
RULES = [
    # (class name, sub label, shifted hue lo, shifted hue hi)
    ("apple",  "red",    0, 18),
    ("orange", "",      18, 35),
    ("apple",  "green", 45, 95),
]
MIN_SAT = 50          # ignore washed-out pixels when estimating hue
MIN_CIRCULARITY = 0.60
MIN_AREA_FRAC = 0.002  # min blob area as a fraction of image area

COLORS = {"apple": (60, 60, 230), "orange": (0, 140, 255)}  # BGR for drawing


def load(path, width=640):
    img = cv2.imread(str(path))
    if img is None:
        sys.exit(f"Could not read image: {path}")
    h, w = img.shape[:2]
    scale = width / w
    return cv2.resize(img, (width, int(h * scale)), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------
# A. SEARCH: foreground mask from difference to the estimated background colour
# ----------------------------------------------------------------------------
def foreground_mask(img):
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Background colour = median of a thin border strip (assumes fruit isn't on the edge)
    b = 8
    border = np.concatenate([
        lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
        lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(border, axis=0)

    # Down-weight lightness so soft shadows are not mistaken for objects
    d = lab - bg
    dist = np.sqrt((0.3 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
    dist8 = np.clip(dist * 4, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(dist8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphology: remove specks, close highlight holes, fill remaining holes
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k9)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, cnts, -1, 255, cv2.FILLED)
    return filled


def components(mask, min_area):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out.append(((lab == i).astype(np.uint8) * 255))
    return out


def trim_shadows(img, fg, min_sat):
    """Fruit is coloured, shadows are not: drop low-saturation foreground pixels so
    shadows don't glue neighbouring fruit together. Use --min-sat 0 to disable
    (needed for white / grey products)."""
    if min_sat <= 0:
        return fg
    sat = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)[..., 1]
    m = ((fg > 0) & (sat >= min_sat)).astype(np.uint8) * 255
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k5)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k9)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 255, cv2.FILLED)
    return out


# ----------------------------------------------------------------------------
# B. SPLIT touching fruit (only runs on blobs that look merged)
# ----------------------------------------------------------------------------
def split_blob(m):
    """Split touching round objects: smoothed distance transform -> one peak per
    object (non-max suppression) -> assign pixels to the nearest peak."""
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    ds = cv2.GaussianBlur(dist, (0, 0), 5)
    r = float(ds.max())
    if r < 3:
        return [m]
    half = max(int(0.5 * r), 2)
    ker = np.ones((2 * half + 1, 2 * half + 1), np.uint8)
    is_peak = (ds == cv2.dilate(ds, ker)) & (ds > 0.55 * r) & (m > 0)
    n, lbl = cv2.connectedComponents(is_peak.astype(np.uint8))
    peaks = []
    for i in range(1, n):
        ys, xs = np.nonzero(lbl == i)
        peaks.append((float(ds[ys[0], xs[0]]), float(xs.mean()), float(ys.mean())))
    peaks.sort(reverse=True)
    kept = []
    for v, x, y in peaks:  # suppress peaks closer than ~1.3 radii to a stronger one
        if all(np.hypot(x - kx, y - ky) >= 1.3 * v for _, kx, ky in kept):
            kept.append((v, x, y))
    if len(kept) < 2:
        return [m]
    # Assign every pixel to a peak: nearest centre, corrected for each fruit's radius
    # (additively-weighted Voronoi; ideal for round objects of slightly different size).
    ys, xs = np.nonzero(m)
    cost = np.stack([np.hypot(xs - x, ys - y) - v for v, x, y in kept])
    owner = cost.argmin(axis=0)
    parts = []
    for k in range(len(kept)):
        p = np.zeros(m.shape, np.uint8)
        p[ys[owner == k], xs[owner == k]] = 255
        parts.append(p)
    return parts


def split_merged(blobs, min_area):
    out = []
    for b in blobs:
        parts = split_blob(b)
        if len(parts) > 1 and all(cv2.countNonZero(p) >= min_area for p in parts):
            out.extend(parts)
        else:
            out.append(b)
    return out


# ----------------------------------------------------------------------------
# C. DESCRIBE each region
# ----------------------------------------------------------------------------
def describe(m, hsv):
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    per = cv2.arcLength(c, True)
    x, y, w, h = cv2.boundingRect(c)
    hull_area = cv2.contourArea(cv2.convexHull(c))

    # colour: only the core of the blob (erode to avoid edge/shadow pixels)
    core = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    sel = (core > 0) & (hsv[..., 1] >= MIN_SAT) & (hsv[..., 2] > 40)
    if sel.sum() < 20:
        sel = core > 0
    hue = (hsv[..., 0][sel].astype(int) + HUE_SHIFT) % 180
    return {
        "bbox": (x, y, w, h),
        "contour": c,
        "area": area,
        "circularity": 4 * np.pi * area / (per ** 2 + 1e-9),
        "solidity": area / (hull_area + 1e-9),
        "aspect": w / float(h),
        "hue": float(np.median(hue)),
        "sat": float(np.median(hsv[..., 1][sel])),
        "val": float(np.median(hsv[..., 2][sel])),
    }


# ----------------------------------------------------------------------------
# D. DECIDE
# ----------------------------------------------------------------------------
def classify(f):
    if f["circularity"] < MIN_CIRCULARITY or not (0.6 < f["aspect"] < 1.6):
        return None
    for name, sub, lo, hi in RULES:
        if lo <= f["hue"] < hi:
            return name, sub
    return None


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default=None)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--min-sat", type=int, default=70,
                    help="drop foreground pixels below this saturation (kills shadows); 0 = off")
    ap.add_argument("--features", action="store_true", help="print per-blob features")
    ap.add_argument("--debug", action="store_true", help="save mask image")
    args = ap.parse_args()

    img = load(args.image, args.width)
    t0 = time.perf_counter()

    mask = foreground_mask(img)
    min_area = MIN_AREA_FRAC * img.shape[0] * img.shape[1]
    mask = trim_shadows(img, mask, args.min_sat)
    blobs = components(mask, min_area)
    blobs = split_merged(blobs, min_area)
    blobs = [b for b in blobs if cv2.countNonZero(b) >= min_area]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    results = []
    for b in blobs:
        f = describe(b, hsv)
        f["label"] = classify(f)
        results.append(f)

    ms = (time.perf_counter() - t0) * 1000

    # --- draw ---
    vis = img.copy()
    counts = {"apple": 0, "orange": 0}
    for i, f in enumerate(results):
        x, y, w, h = f["bbox"]
        if args.features:
            print(f"#{i:2d} bbox=({x},{y},{w},{h}) area={f['area']:.0f} "
                  f"circ={f['circularity']:.2f} sol={f['solidity']:.2f} "
                  f"aspect={f['aspect']:.2f} hue*={f['hue']:.0f} "
                  f"S={f['sat']:.0f} V={f['val']:.0f} -> {f['label']}")
        if f["label"] is None:
            cv2.rectangle(vis, (x, y), (x + w, y + h), (150, 150, 150), 1)
            continue
        name, sub = f["label"]
        counts[name] += 1
        col = COLORS[name]
        cv2.drawContours(vis, [f["contour"]], -1, col, 2)
        cv2.rectangle(vis, (x, y), (x + w, y + h), col, 1)
        text = f"{name}{' (' + sub + ')' if sub else ''}"
        cv2.putText(vis, text, (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)

    summary = f"{counts['apple']} apples, {counts['orange']} oranges"
    cv2.putText(vis, summary, (10, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(vis, summary, (10, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)

    p = Path(args.image)
    out = args.out or str(p.with_name(p.stem + "_labeled.jpg"))
    cv2.imwrite(out, vis)
    if args.debug:
        cv2.imwrite(str(p.with_name(p.stem + "_mask.png")), mask)

    print(f"{summary}  | unmatched blobs: {sum(f['label'] is None for f in results)}"
          f"  | processing time: {ms:.1f} ms  | saved {out}")


if __name__ == "__main__":
    main()
