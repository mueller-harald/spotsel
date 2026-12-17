"""Flugzeug im Bild finden (Bounding Box).

1. Wenn ``ultralytics`` installiert ist: YOLO (COCO-Klasse "airplane"),
   standardmäßig das Segmentierungsmodell – es liefert zusätzlich die
   Umrissmaske, aus der die Ansicht (Seite / Front / unten) bestimmt wird.
   Findet YOLO kein Flugzeug, gilt das Bild als „kein Flugzeug“ (offtopic).
2. Sonst eine Heuristik für Seitenaufnahmen: Der Hintergrund (Himmel,
   Baumreihe, Piste, Gras) ist in waagrechten Bändern recht gleichförmig.
   Für jede Zeile wird die typische Hintergrundfarbe aus dem linken und
   rechten Bildrand geschätzt; was davon deutlich abweicht, ist Vordergrund.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_yolo = None
_yolo_failed = False


def _get_yolo(model_name: str):
    global _yolo, _yolo_failed
    if _yolo is None and not _yolo_failed:
        try:
            from ultralytics import YOLO  # type: ignore
            _yolo = YOLO(model_name)
        except Exception:
            _yolo_failed = True
    return _yolo


def yolo_available(model_name: str) -> bool:
    return _get_yolo(model_name) is not None


def detect_yolo(bgr: np.ndarray, model_name: str = "yolo11n-seg.pt", min_conf: float = 0.25,
                low_conf: float = 0.10):
    """((x, y, w, h), maske) des größten Flugzeugs oder None.

    Boxen mit ``min_conf`` werden bevorzugt; nur wenn es keine gibt, zählen
    auch unsichere ab ``low_conf`` (kleine oder kontrastarme Flugzeuge).
    Die Maske (bool, Größe der Box) gibt es nur bei Segmentierungsmodellen.
    """
    model = _get_yolo(model_name)
    if model is None:
        return None
    res = model.predict(bgr, verbose=False, conf=low_conf, classes=[4])  # 4 = airplane
    cands = []
    for r in res:
        polys = r.masks.xy if getattr(r, "masks", None) is not None else None
        for i, b in enumerate(r.boxes):
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
            poly = polys[i] if polys is not None and i < len(polys) else None
            cands.append((float(b.conf[0]) >= min_conf, (x2 - x1) * (y2 - y1), (x1, y1, x2, y2), poly))
    if not cands:
        return None
    _, _, (x1, y1, x2, y2), poly = max(cands, key=lambda c: (c[0], c[1]))
    box = (int(x1), int(y1), max(1, int(x2 - x1)), max(1, int(y2 - y1)))
    mask = None
    if poly is not None and len(poly) >= 3:
        mask = np.zeros((box[3], box[2]), np.uint8)
        pts = np.round(np.asarray(poly, np.float32) - [box[0], box[1]]).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
        mask = mask.astype(bool)
    return box, mask


def detect_heuristic(bgr_in: np.ndarray, work_width: int = 800):
    """Box im Koordinatensystem von ``bgr_in``; gerechnet wird intern auf ``work_width``."""
    scale = min(1.0, work_width / bgr_in.shape[1])
    bgr = cv2.resize(bgr_in, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr_in
    found = _detect_heuristic(bgr)
    if found is None:
        return None
    box, mask = found
    return tuple(int(round(v / scale)) for v in box), mask


def _detect_heuristic(bgr: np.ndarray):
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)

    # Hintergrundfarbe je Zeile aus linkem und rechtem Randstreifen (gemeinsamer Median).
    # Ein Pixel gilt als Hintergrund, wenn es der Randfarbe einer der benachbarten
    # Zeilen (± ~3 % Bildhöhe) ähnelt – so stören unruhige Baumreihen nicht.
    sw = max(4, w // 20)
    bg = np.median(np.concatenate([lab[:, :sw], lab[:, -sw:]], axis=1), axis=1)   # (h, 3)
    K = max(2, int(0.03 * h))
    step = max(1, K // 6)
    diff = np.full((h, w), np.inf, np.float32)
    for d in range(-K, K + 1, step):
        sh = np.take(bg, np.clip(np.arange(h) + d, 0, h - 1), axis=0)
        np.minimum(diff, np.linalg.norm(lab - sh[:, None, :], axis=2), out=diff)

    # Textur: Kanten, die in den Randstreifen benachbarter Zeilen nicht vorkommen
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    grad = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    grad = cv2.GaussianBlur(grad, (0, 0), 3)
    gb = np.median(np.concatenate([grad[:, :sw], grad[:, -sw:]], axis=1), axis=1)
    gb = cv2.dilate(gb.reshape(h, 1).astype(np.float32), np.ones((2 * K + 1, 1), np.uint8)).ravel()
    tex = np.clip(grad - 1.5 * gb[:, None], 0, None)

    score = diff / (np.percentile(diff, 99) + 1e-6) + 0.5 * tex / (np.percentile(tex, 99) + 1e-6)
    s8 = np.clip(score * 255 / max(score.max(), 1e-6), 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(s8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Hysterese: schwache Bereiche (z. B. Rumpfunterseite im Schatten) zählen mit,
    # wenn sie an starke Bereiche grenzen
    strong = s8 > max(thr, 40)
    weak = (s8 > max(0.4 * thr, 20)).astype(np.uint8)
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    mask = keep[lab].astype(np.uint8) * 255

    # dünne Verbindungen (Fahrwerksbeine zur Piste) kappen, dann Löcher schließen
    ko = max(3, w // 150)
    kc = max(3, w // 80)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))

    # Zeilen, die von Rand zu Rand belegt sind (schräge Baumreihe, Pistenkante), entfernen,
    # damit das Flugzeug nicht über die Räder mit dem Hintergrund verschmilzt
    e = max(2, w // 50)
    band_rows = mask[:, :e].any(1) & mask[:, -e:].any(1) & (mask.mean(1) > 0.6 * 255)
    mask[band_rows] = 0

    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return None

    def is_band(i):  # Horizont, Baumreihe, Pistenkante: reicht von Rand zu Rand
        x, y, bw, bh, _ = stats[i]
        return x <= 1 and x + bw >= w - 1

    # Hauptkomponente: groß, eher mittig, kein Hintergrundband
    best, best_val = -1, 0.0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 0.005 * w * h:
            continue
        cx, cy = cents[i]
        central = 1.0 - 0.8 * (abs(cx - w / 2) / (w / 2)) ** 2 - 0.5 * (abs(cy - h / 2) / (h / 2)) ** 2
        val = area * max(central, 0.05) * (0.05 if is_band(i) else 1.0)
        if val > best_val:
            best, best_val = i, val
    if best < 0:
        return None
    x, y, bw, bh, area = stats[best]
    x2, y2 = x + bw, y + bh
    # Nahe, nennenswerte Teile dazunehmen (z. B. abgesetztes Leitwerk, Triebwerke)
    pad_x, pad_y = 0.05 * w, 0.05 * h
    for i in range(1, n):
        if i == best:
            continue
        xi, yi, wi, hi, ai = stats[i]
        if ai < 0.08 * area or is_band(i):
            continue
        if xi < x2 + pad_x and xi + wi > x - pad_x and yi < y2 + pad_y and yi + hi > y - pad_y:
            x, y = min(x, xi), min(y, yi)
            x2, y2 = max(x2, xi + wi), max(y2, yi + hi)
    return (int(x), int(y), int(x2 - x), int(y2 - y)), mask[y:y2, x:x2] > 0


@dataclass
class Detection:
    box: tuple[int, int, int, int]
    source: str                      # "yolo" | "heuristik" | "fallback"
    mask: np.ndarray | None          # bool, Größe der Box (oder skaliert)
    aircraft: bool | None            # True/False laut YOLO, None = unbekannt (ohne YOLO)


def detect_aircraft(bgr_small: np.ndarray, method: str = "auto",
                    yolo_model: str = "yolo11n-seg.pt") -> Detection:
    """Flugzeug im Koordinatensystem von bgr_small suchen."""
    aircraft = None
    if method in ("auto", "yolo"):
        found = detect_yolo(bgr_small, yolo_model)
        if found:
            return Detection(found[0], "yolo", found[1], True)
        if yolo_available(yolo_model):
            aircraft = False
    if method in ("auto", "heuristic", "yolo"):
        found = detect_heuristic(bgr_small)
        if found and found[0][2] > 0.15 * bgr_small.shape[1]:
            return Detection(found[0], "heuristik", found[1], aircraft)
    h, w = bgr_small.shape[:2]
    return Detection((int(0.1 * w), int(0.25 * h), int(0.8 * w), int(0.5 * h)), "fallback", None, aircraft)


# ---------------------------------------------------------------- Ansicht

VIEW_SIDE = "seite"
VIEW_FRONT = "front/heck"
VIEW_STEEP = "unten/oben"
VIEW_UNCLEAR = "unklar"


def classify_view(mask: np.ndarray | None, box, min_aspect: float = 1.5) -> tuple[str, str]:
    """Ansicht des Flugzeugs aus seinem Umriss: (ansicht, messwerte).

    Gemessen wird, wie hoch der Umriss in jedem Spaltenabschnitt reicht
    (1 = bis zur Oberkante). Von der Seite ragt das Seitenleitwerk an
    *einem* Ende ganz nach oben, das andere Ende (Bug) bleibt niedrig.
    Von vorn/hinten steht das Leitwerk in der Mitte, beide Enden
    (Flügelspitzen) sind niedrig und etwa gleich hoch. Von unten/oben
    (Bauch, Draufsicht, steile Schräglage) ist der Umriss kaum breiter als hoch.
    """
    aspect = box[2] / max(1, box[3])
    if mask is None or mask.sum() < 50:
        if aspect < min_aspect:
            return VIEW_STEEP, f"bxh={aspect:.2f}"
        return VIEW_UNCLEAR, f"bxh={aspect:.2f}"
    cols = np.flatnonzero(mask.any(0))
    rows = np.flatnonzero(mask.any(1))
    m = mask[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    H, W = m.shape
    aspect = W / max(1, H)
    if aspect < min_aspect:
        return VIEW_STEEP, f"bxh={aspect:.2f}"
    has = m.any(0)
    top = np.where(has, m.argmax(0), H)
    elev = (H - top) / H                     # 1 = Spalte reicht bis zur Oberkante
    q = max(1, int(0.2 * W))
    e_l, e_r = float(elev[:q].max()), float(elev[-q:].max())
    hi, lo = max(e_l, e_r), min(e_l, e_r)
    info = f"bxh={aspect:.2f} enden={e_l:.2f}/{e_r:.2f}"
    if hi >= 0.85 and lo <= 0.75 * hi:
        return VIEW_SIDE, info
    if hi < 0.7 and lo >= 0.6 * hi:
        return VIEW_FRONT, info
    return VIEW_UNCLEAR, info
