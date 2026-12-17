"""Kennzeichen (Registration) per Tesseract-OCR lesen und prüfen."""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None

# ICAO-Nationalitätskennzeichen, die mit Bindestrich geschrieben werden
PREFIXES = """
A2 A3 A40 A5 A6 A7 A8 A9C AP B C C2 C3 C5 C6 C9 CC CN CP CS CU CX D D2 D4 D6 DQ
E3 E5 E7 EC EI EK EP ER ES ET EW EX EY EZ F G H4 HA HB HC HH HI HK HP HR HS HZ I
J2 J3 J5 J6 J7 J8 JU JY LN LV LX LY LZ M OB OD OE OH OK OM OO OY P P2 P4 PH PJ PK
PP PR PS PT PU PZ RA RP S2 S5 S7 S9 SE SP ST SU SX T7 T8A T9 TC TF TG TI TJ TL TN
TR TS TT TU TY TZ UK UN UP UR V2 V3 V4 V5 V6 V7 V8 VH VN VP VQ VT XA XB XC XT XU
XY YA YI YJ YK YL YN YR YS YU YV Z Z3 ZA ZK ZP ZS 2 3A 3B 3C 3D 3X 4K 4L 4O 4R 4W
4X 5A 5B 5H 5N 5R 5T 5U 5V 5W 5X 5Y 6O 6V 6Y 7O 7P 7Q 7T 8P 8Q 8R 9A 9G 9H 9J 9K
9L 9M 9N 9Q 9U 9V 9XR 9Y
""".split()

# Länder, deren zivile Kennzeichen hinter dem Präfix nur Buchstaben haben
# (Wert = übliche Länge). Ermöglicht OCR-Korrektur 0→O, 1→I usw.
LETTER_SUFFIX = {"D": 4, "G": 4, "F": 4, "I": 4, "C": 4, "HB": 3, "OE": 3, "EC": 3, "EI": 3,
                 "SE": 3, "OY": 3, "LN": 3, "TC": 3, "9H": 3, "VH": 3, "OO": 3, "LX": 3,
                 "CS": 3, "SX": 3, "TF": 3, "YR": 3, "LZ": 3, "HA": 3, "OM": 3, "S5": 3,
                 "9A": 3, "ES": 3, "YL": 3, "LY": 3, "A6": 3, "A7": 3, "ZS": 3, "ZK": 3}

_DIG2LET = str.maketrans("0125846", "OIZSBAG")

_pref = "|".join(sorted(PREFIXES, key=len, reverse=True))
_RE_HYPHEN = re.compile(rf"(?<![A-Z0-9])({_pref})-([A-Z0-9]{{2,5}})(?![A-Z0-9])")
_RE_N = re.compile(r"(?<![A-Z0-9])(N[1-9][0-9]{0,4}[A-Z]{0,2})(?![A-Z0-9])")
_RE_JA = re.compile(r"(?<![A-Z0-9])(JA[0-9]{2}[0-9A-Z]{2}|HL[0-9]{4})(?![A-Z0-9])")

_WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"


@dataclass
class RegResult:
    text: str
    conf: float          # 0..1 (OCR-Konfidenz)
    complete: float      # 0..1 (vollständig & sicher lesbar)
    box: tuple[int, int, int, int] | None = None  # im Vollbild


def normalize(prefix: str, suffix: str) -> str | None:
    if prefix in LETTER_SUFFIX:
        n = LETTER_SUFFIX[prefix]
        cand = suffix.translate(_DIG2LET)
        if len(cand) == n and cand.isalpha():
            return f"{prefix}-{cand}"
        if prefix == "D" and suffix.isdigit() and len(suffix) == 4:   # Segelflugzeuge
            return f"D-{suffix}"
        return None
    return f"{prefix}-{suffix}"


def find_registrations(text: str) -> list[str]:
    text = text.upper()
    out = []
    for m in _RE_HYPHEN.finditer(text):
        r = normalize(m.group(1), m.group(2))
        if r:
            out.append(r)
    if len(text) <= 8 and "-" not in text:   # ohne Bindestrich nur bei kurzen, isolierten Tokens
        for rx in (_RE_N, _RE_JA):
            m = rx.fullmatch(text)
            if m:
                out.append(m.group(1))
        # Bindestrich von der OCR verschluckt: "DAIBA" -> "D-AIBA"
        for p, n in LETTER_SUFFIX.items():
            if len(text) == len(p) + n and text.startswith(p):
                r = normalize(p, text[len(p):])
                if r:
                    out.append(r)
    return out


def _ocr_lines(img: np.ndarray):
    """Liefert Zeilen als Liste von Wörtern (text, conf, x, y, w, h)."""
    d = pytesseract.image_to_data(
        img, config=f"--psm 11 -c tessedit_char_whitelist={_WHITELIST}",
        output_type=pytesseract.Output.DICT)
    lines: dict[tuple, list] = {}
    for i, t in enumerate(d["text"]):
        t = (t or "").strip()
        if not t:
            continue
        key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        lines.setdefault(key, []).append(
            (t, float(d["conf"][i]), d["left"][i], d["top"][i], d["width"][i], d["height"][i]))
    return list(lines.values())


def available() -> bool:
    """pytesseract installiert *und* das Tesseract-Programm auffindbar?"""
    if pytesseract is None:
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def read_registration(bgr_full: np.ndarray, bbox_full, target_width: int = 2000) -> RegResult | None:
    if pytesseract is None:
        return None
    H, W = bgr_full.shape[:2]
    x, y, w, h = bbox_full
    px, py = int(0.03 * w), int(0.15 * h)
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(W, x + w + px), min(H, y + h + py)
    roi = bgr_full[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    gray0 = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    def scaled(tw):
        s = min(2.0, tw / gray0.shape[1])
        if abs(s - 1.0) <= 0.05:
            return gray0, 1.0
        return cv2.resize(gray0, None, fx=s, fy=s,
                          interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA), s

    # Schriftgröße und -farbe sind unbekannt: mehrere Maßstäbe und Vorverarbeitungen,
    # Abbruch sobald ein Kennzeichen sicher gelesen wurde
    tw1, tw2 = target_width, target_width // 2
    jobs = [(tw1, "adapt"), (tw1, "clahe"), (tw1, "adapt_inv"), (tw2, "adapt"),
            (tw1, "clahe_inv"), (tw2, "adapt_inv")]
    best: RegResult | None = None
    for tw, mode in jobs:
        gray, s = scaled(tw)
        if mode.startswith("adapt"):
            img = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)
        else:
            img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        if mode.endswith("_inv"):
            img = 255 - img
        for words in _ocr_lines(img):
            # Einzelwörter und benachbarte Wortpaare (OCR trennt "D-" und "AIBA" gelegentlich)
            spans = [(i, i) for i in range(len(words))] + [(i, i + 1) for i in range(len(words) - 1)]
            for a, b in spans:
                ws = words[a:b + 1]
                joined = ["".join(w[0] for w in ws)]
                if b > a:
                    joined.append("-".join(w[0] for w in ws))
                for txt in joined:
                    for reg in find_registrations(txt):
                        conf = max(0.0, min(1.0, np.mean([w[1] for w in ws]) / 100.0))
                        bx = min(w[2] for w in ws); by = min(w[3] for w in ws)
                        bx2 = max(w[2] + w[4] for w in ws); by2 = max(w[3] + w[5] for w in ws)
                        fb = (int(x0 + bx / s), int(y0 + by / s), int((bx2 - bx) / s), int((by2 - by) / s))
                        # am Bildrand angeschnitten?
                        edge = fb[0] < 0.01 * W or fb[0] + fb[2] > 0.99 * W
                        complete = conf * (0.5 if edge else 1.0)
                        if best is None or complete > best.complete:
                            best = RegResult(reg, conf, complete, fb)
        if best and best.complete > 0.85:
            break
    return best
