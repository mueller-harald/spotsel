"""Bewertung: Schärfe und Sonnenlicht."""
from __future__ import annotations

import cv2
import numpy as np


def _roi(img: np.ndarray, bbox):
    x, y, w, h = bbox
    H, W = img.shape[:2]
    return img[max(0, y):min(H, y + h), max(0, x):min(W, x + w)]


def sharpness(bgr_full: np.ndarray, bbox_full, ref_width: int = 1600) -> float:
    """Schärfe des Flugzeugs.

    Mittel der stärksten 2 % Kantengradienten (Kantensteilheit) auf einer
    leicht entrauschten, auf einheitliche Breite skalierten Flugzeugregion,
    kombiniert mit der Laplace-Varianz. Bewegungs- und Fokusunschärfe senken
    beide Werte; großflächige glatte Rumpfflächen stören nicht.
    """
    roi = _roi(bgr_full, bbox_full)
    if roi.size == 0:
        return 0.0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if gray.shape[1] > ref_width:
        s = ref_width / gray.shape[1]
        gray = cv2.resize(gray, (ref_width, max(1, round(gray.shape[0] * s))), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy).ravel()
    k = max(1, int(0.02 * mag.size))
    top = float(np.mean(np.partition(mag, -k)[-k:]))
    lap = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    return top + 2.0 * np.sqrt(lap)


def sun_score(bgr_small: np.ndarray, bbox_small) -> float:
    """0..1 – wie 'sonnig' wirkt das Bild?

    Sonne bedeutet: kräftiger Kontrast und helle Lichter auf dem Flugzeug,
    gesättigte Farben, oft blauer Himmel. Gegenlicht (Flugzeug viel dunkler
    als der Hintergrund) wird abgewertet.
    """
    lab = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    L = lab[:, :, 0].astype(np.float32)
    roi_L = _roi(L, bbox_small)
    if roi_L.size == 0:
        roi_L = L

    contrast = min(1.0, float(np.std(roi_L)) / 60.0)
    highlights = float(np.percentile(roi_L, 99)) / 255.0
    sat = min(1.0, float(np.mean(hsv[:, :, 1])) / 110.0)

    # Blauer Himmel im oberen Bildbereich (außerhalb des Flugzeugs)
    top = hsv[: max(1, bgr_small.shape[0] // 4)]
    hue, s, v = top[:, :, 0], top[:, :, 1], top[:, :, 2]
    blue = float(np.mean((hue >= 90) & (hue <= 130) & (s > 60) & (v > 90)))

    # Gegenlicht
    mask = np.ones(L.shape, bool)
    x, y, w, h = bbox_small
    mask[max(0, y):y + h, max(0, x):x + w] = False
    bg_med = float(np.median(L[mask])) if mask.any() else float(np.median(L))
    ratio = float(np.median(roi_L)) / max(bg_med, 1.0)
    backlight = 0.0 if ratio >= 0.65 else min(1.0, (0.65 - ratio) / 0.35)

    score = 0.35 * contrast + 0.2 * highlights + 0.2 * sat + 0.25 * blue
    return float(np.clip(score * (1.0 - 0.6 * backlight), 0.0, 1.0))
