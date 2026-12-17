"""Bilder laden (mit EXIF-Orientierung) und Aufnahmezeit lesen."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

SUPPORTED = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}

# EXIF-Tags
_DATETIME_ORIGINAL = 0x9003
_SUBSEC_ORIGINAL = 0x9291
_DATETIME = 0x0132
_EXIF_IFD = 0x8769


@dataclass(eq=False)
class Photo:
    path: Path
    taken: datetime
    # Analyse-Ergebnisse (werden später gefüllt)
    work_size: tuple[int, int] = (0, 0)                # Breite, Höhe des Analysebildes
    bbox: tuple[int, int, int, int] | None = None      # x, y, w, h im Analysebild
    angle: float | None = None                         # Horizontkorrektur in Grad
    sharp_rel: float = 1.0
    group_reg: str | None = None
    bbox_source: str = ""
    sharpness: float = 0.0
    sun: float = 0.0
    reg_text: str | None = None
    reg_conf: float = 0.0
    reg_complete: float = 0.0
    reg_box: tuple[int, int, int, int] | None = None   # Lage des Kennzeichens im Analysebild
    reg_score: float = 0.0                              # Kennzeichen-Kriterium für das Ranking
    cut_off: bool = False                               # Flugzeug vom Bildrand angeschnitten
    signature: np.ndarray | None = field(default=None, repr=False)
    score: float = 0.0
    group: int = -1
    aircraft: bool | None = None                        # laut YOLO Flugzeug ja/nein, None = unbekannt
    yolo_miss: bool = False                             # YOLO lief, fand aber kein Flugzeug
    view: str = ""                                      # seite | front/heck | unten/oben | unklar
    view_info: str = ""                                 # Messwerte der Ansichtsbestimmung
    category: str = ""                                  # selected | offtopic | specials | trash | unsorted
    reason: str = ""                                    # Begründung der Kategorie
    error: str = ""                                     # Fehler beim Lesen/Analysieren


def list_images(folder: Path, recursive: bool = False) -> list[Path]:
    it = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in SUPPORTED)


def read_taken(path: Path) -> datetime:
    """Aufnahmezeit aus EXIF (inkl. Sub-Sekunden); Fallback: Datei-Änderungszeit."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            sub = exif.get_ifd(_EXIF_IFD)
            raw = sub.get(_DATETIME_ORIGINAL) or exif.get(_DATETIME)
            if raw:
                dt = datetime.strptime(str(raw).strip("\x00 "), "%Y:%m:%d %H:%M:%S")
                ss = str(sub.get(_SUBSEC_ORIGINAL, "") or "").strip("\x00 ")
                if ss.isdigit():
                    dt = dt.replace(microsecond=int((ss + "000000")[:6]))
                return dt
    except Exception:
        pass
    return datetime.fromtimestamp(path.stat().st_mtime)


def load_pil(path: Path) -> Image.Image:
    """Lädt das Bild und dreht es gemäß EXIF-Orientierung."""
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    return im


def pil_to_bgr(im: Image.Image) -> np.ndarray:
    if im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    arr = np.asarray(im)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def downscale(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img, s
