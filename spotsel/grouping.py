"""Bilder zu Serien (= ein Flugzeug) zusammenfassen.

Grundregel: eine neue Serie beginnt, wenn zwischen zwei Aufnahmen mehr als
``gap_seconds`` liegen. Zusätzlich wird getrennt, wenn das Flugzeug im
nächsten Bild farblich deutlich anders aussieht (zwei Flugzeuge kurz
hintereinander) oder die OCR zwei sicher unterschiedliche Kennzeichen liefert.
"""
from __future__ import annotations

import cv2
import numpy as np

from .imageio import Photo


def color_signature(bgr_small: np.ndarray, bbox: tuple[int, int, int, int] | None) -> np.ndarray:
    """HSV-Histogramm der Flugzeugregion (bzw. Bildmitte), normiert."""
    h, w = bgr_small.shape[:2]
    if bbox:
        x, y, bw, bh = bbox
        roi = bgr_small[max(0, y):y + bh, max(0, x):x + bw]
    else:
        roi = bgr_small[h // 4: 3 * h // 4, w // 6: 5 * w // 6]
    if roi.size == 0:
        roi = bgr_small
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
    return hist.flatten()


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_CORREL))


def _same_reg(a: Photo, b: Photo) -> bool | None:
    """True/False wenn beide Kennzeichen sicher gelesen wurden, sonst None."""
    if a.reg_text and b.reg_text and a.reg_complete >= 0.8 and b.reg_complete >= 0.8:
        return a.reg_text == b.reg_text
    return None


def group_photos(photos: list[Photo], gap_seconds: float = 10.0,
                 min_similarity: float = 0.35) -> list[list[Photo]]:
    photos = sorted(photos, key=lambda p: (p.taken, p.path.name))
    groups: list[list[Photo]] = []
    for p in photos:
        if not groups:
            groups.append([p])
            continue
        prev = groups[-1][-1]
        gap = (p.taken - prev.taken).total_seconds()
        new = gap > gap_seconds
        if not new:
            same = _same_reg(prev, p)
            if same is False:
                new = True
            elif same is None and p.signature is not None and prev.signature is not None:
                new = similarity(p.signature, prev.signature) < min_similarity
        if new:
            groups.append([p])
        else:
            groups[-1].append(p)
    for i, g in enumerate(groups):
        for p in g:
            p.group = i
    return groups
