"""Korrekturen: Horizont geraderichten und formatfüllend zuschneiden."""
from __future__ import annotations

import math

import cv2
import numpy as np


def horizon_angle(bgr_small: np.ndarray, bbox_small, max_angle: float = 8.0) -> float | None:
    """Neigung des Horizonts in Grad (positiv = Linien fallen nach rechts ab).

    Gesucht werden lange, fast waagrechte Linien außerhalb des Flugzeugs
    (Horizont, Pistenkante, Baumreihe, Gebäudekanten). Werden keine
    eindeutigen Linien gefunden (z. B. Flugzeug vor blauem Himmel),
    kommt ``None`` zurück und es wird nicht gedreht.
    """
    h, w = bgr_small.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 40, 120)
    x, y, bw, bh = bbox_small
    px, py = int(0.03 * bw), int(0.06 * bh)
    edges[max(0, y - py):y + bh + py, max(0, x - px):x + bw + px] = 0

    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=max(60, w // 12),
                            minLineLength=int(0.2 * w), maxLineGap=int(0.02 * w))
    if lines is None:
        return None
    angles, weights = [], []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):   # OpenCV 4: (N,1,4), OpenCV 5: (N,4)
        a = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if a > 90:
            a -= 180
        elif a < -90:
            a += 180
        if abs(a) <= max_angle:
            angles.append(a)
            weights.append(math.hypot(x2 - x1, y2 - y1))
    if not angles or sum(weights) < 0.4 * w:
        return None
    angles, weights = np.array(angles), np.array(weights)
    order = np.argsort(angles)
    cum = np.cumsum(weights[order])
    med = float(angles[order][np.searchsorted(cum, cum[-1] / 2)])
    # Konsistenz: Großteil der Linienlänge muss nahe am Median liegen
    near = weights[np.abs(angles - med) < 1.0].sum() / weights.sum()
    if near < 0.6:
        return None
    return med


def _max_inner_rect(w: int, h: int, angle_deg: float):
    """Größtes achsparalleles Rechteck ohne schwarze Ecken nach Drehung (zentriert)."""
    a = math.radians(abs(angle_deg))
    if a < 1e-6:
        return 0, 0, w, h
    sin_a, cos_a = math.sin(a), math.cos(a)
    long_side, short_side = (w, h) if w >= h else (h, w)
    if short_side <= 2 * sin_a * cos_a * long_side:
        x = 0.5 * short_side
        wr, hr = (x / sin_a, x / cos_a) if w >= h else (x / cos_a, x / sin_a)
    else:
        cos_2a = cos_a * cos_a - sin_a * sin_a
        wr, hr = (w * cos_a - h * sin_a) / cos_2a, (h * cos_a - w * sin_a) / cos_2a
    wr, hr = int(wr), int(hr)
    return (w - wr) // 2, (h - hr) // 2, wr, hr


def rotate_image(bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    """Dreht um die Bildmitte (gleiche Leinwandgröße). Positiver Winkel = gegen den Uhrzeigersinn."""
    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def valid_rect(w: int, h: int, angle_deg: float | None):
    """Bereich ohne (aufgefüllte) Ecken nach der Drehung."""
    return _max_inner_rect(w, h, angle_deg or 0.0)


def parse_aspect(spec: str, w: int, h: int) -> float | None:
    if spec == "original":
        return w / h
    if spec == "frei":
        return None
    a, b = spec.replace("/", ":").split(":")
    return float(a) / float(b)


def compute_crop(bbox, valid, aspect: float | None, margin_x: float = 0.06, margin_y: float = 0.10):
    """Zuschnitt: Flugzeug + etwas Luft links/rechts, im gewünschten Seitenverhältnis."""
    bx, by, bw, bh = bbox
    vx, vy, vw, vh = valid
    cw = bw * (1 + 2 * margin_x)
    ch_min = bh * (1 + 2 * margin_y)
    if aspect is None:
        ch = ch_min
    else:
        ch = cw / aspect
        if ch < ch_min:
            ch = ch_min
            cw = ch * aspect
    if cw > vw:
        cw = vw
        ch = cw / aspect if aspect else min(ch, vh)
    if ch > vh:
        ch = vh
        cw = ch * aspect if aspect else min(cw, vw)
    cx, cy = bx + bw / 2, by + bh / 2
    x0 = min(max(cx - cw / 2, vx), vx + vw - cw)
    y0 = min(max(cy - ch / 2, vy), vy + vh - ch)
    return int(round(x0)), int(round(y0)), int(round(cw)), int(round(ch))
