"""Kennzeichen (Registration) mit Claude (Vision) lesen.

Das Bild wird auf das Flugzeug zugeschnitten, so verkleinert, wie Claude es ohnehin verarbeiten
würde (dann stimmen die zurückgegebenen Pixelkoordinaten direkt), und als JPEG an die API geschickt.
Claude antwortet mit festem JSON: Kennzeichen nur, wenn es vollständig lesbar ist, dazu Sicherheit,
Lage im Bild, Airline und Typ.
"""
from __future__ import annotations

import base64
import json
import math
import re
from dataclasses import dataclass

import cv2
import numpy as np

try:
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None

DEFAULT_MODEL = "claude-opus-5-5"
# Bildgrenzen der hochauflösenden Modelle (Claude 4.7 und neuer): lange Kante, Bild-Tokens
MAX_EDGE, MAX_TOKENS = 2576, 4784
# Modelle mit serverseitigem Fallback bei einer Ablehnung (refusal)
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5"}

_CONF = {"high": 0.95, "medium": 0.7, "low": 0.4}
_RE_REG = re.compile(r"^[A-Z0-9]{1,3}-?[A-Z0-9]{1,6}$")

PROMPT = """This is a crop of a photo of an aircraft, taken by a plane spotter.
Read the aircraft's registration (e.g. D-AIBA, N123AB, OE-LBO, 9H-AEO, JA801A, HB-JVA).
Rules:
- Give "registration" only if the complete registration is actually visible and legible in this image,
  written as painted (with its hyphen). Never guess or complete it from the airline, the type or a
  partial code on a gear door; titles and slogans such as "LUFTHANSA GROUP" are not registrations.
  If it is not fully legible, set "registration" to "" and put what you can read into "partial".
- "confidence": high = every character certain, medium = one character uncertain, low = several.
- "box": the registration's position in this image as absolute pixels [x, y, width, height]
  (origin top left); [] if there is no registration.
- "airline" and "aircraft_type" (e.g. "A320", "E190") as far as you recognise them, else "".
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "registration": {"type": "string"},
        "partial": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "box": {"type": "array", "items": {"type": "integer"}},
        "airline": {"type": "string"},
        "aircraft_type": {"type": "string"},
    },
    "required": ["registration", "partial", "confidence", "box", "airline", "aircraft_type"],
    "additionalProperties": False,
}


@dataclass
class RegResult:
    text: str
    conf: float          # 0..1 (Sicherheit laut Claude)
    complete: float      # 0..1 (vollständig & sicher lesbar)
    box: tuple[int, int, int, int] | None = None  # im Vollbild (Arbeitsauflösung)
    airline: str = ""
    aircraft_type: str = ""


_client = None


def _get_client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def available(model: str = DEFAULT_MODEL) -> str | None:
    """None, wenn Kennzeichen gelesen werden können, sonst der Grund (für einen Hinweis)."""
    if anthropic is None:
        return "Python-Paket 'anthropic' fehlt (pip install anthropic)"
    try:
        _get_client().models.retrieve(model)      # kostet nichts, prüft Anmeldung und Modell
        return None
    except Exception as e:
        return f"Claude-API nicht erreichbar ({type(e).__name__}: {e})"


def resized_size(width: int, height: int, max_edge: int = MAX_EDGE, max_tokens: int = MAX_TOKENS) -> tuple[int, int]:
    """Die Größe, auf die Claude ein Bild verkleinert (Kacheln à 28 px)."""
    def fits(w, h):
        return (math.ceil(w / 28) * 28 <= max_edge and math.ceil(h / 28) * 28 <= max_edge
                and math.ceil(w / 28) * math.ceil(h / 28) <= max_tokens)
    if fits(width, height):
        return width, height
    if height > width:
        h, w = resized_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def clean(text: str) -> str | None:
    """Antwort auf ein plausibles Kennzeichen prüfen (Großbuchstaben, ohne Leerzeichen)."""
    t = re.sub(r"\s+", "", (text or "").upper())
    return t if _RE_REG.match(t) else None


def parse_answer(data: dict, x0: int, y0: int, s: float) -> RegResult | None:
    reg = clean(data.get("registration", ""))
    if not reg:
        return None
    conf = _CONF.get(data.get("confidence"), 0.4)
    box = None
    b = data.get("box") or []
    if len(b) == 4 and b[2] > 0 and b[3] > 0:
        box = (int(x0 + b[0] / s), int(y0 + b[1] / s), int(b[2] / s), int(b[3] / s))
    return RegResult(reg, conf, conf, box, data.get("airline", ""), data.get("aircraft_type", ""))


def _request(model: str, jpeg_b64: str):
    kw = dict(
        model=model,
        max_tokens=4000,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg_b64}},
            {"type": "text", "text": PROMPT},
        ]}],
    )
    c = _get_client()
    if model in _FALLBACK_MODELS:      # Ablehnung → dieselbe Anfrage auf dem Fallback-Modell
        return c.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
    return c.messages.create(**kw)


def read_registration(bgr_full: np.ndarray, bbox_full, model: str = DEFAULT_MODEL,
                      max_edge: int = 2000) -> RegResult | None:
    if anthropic is None:
        return None
    H, W = bgr_full.shape[:2]
    x, y, w, h = bbox_full
    px, py = int(0.03 * w), int(0.15 * h)
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(W, x + w + px), min(H, y + h + py)
    roi = bgr_full[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    rw, rh = resized_size(roi.shape[1], roi.shape[0], min(max_edge, MAX_EDGE))
    s = rw / roi.shape[1]
    if s < 1.0:
        roi = cv2.resize(roi, (rw, rh), interpolation=cv2.INTER_AREA)
    else:
        s = 1.0
    ok, buf = cv2.imencode(".jpg", roi, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return None
    try:
        resp = _request(model, base64.standard_b64encode(buf.tobytes()).decode("ascii"))
    except anthropic.APIError as e:
        print(f"Hinweis: Kennzeichen nicht gelesen ({type(e).__name__}: {e})")
        return None
    if resp.stop_reason != "end_turn":           # refusal, max_tokens …
        return None
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    r = parse_answer(data, x0, y0, s)
    if r and r.box:
        bx, _, bw, _ = r.box                     # am Bildrand angeschnitten?
        if bx < 0.01 * W or bx + bw > 0.99 * W:
            r.complete *= 0.5
    return r
