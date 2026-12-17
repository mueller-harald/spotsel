"""Erzeugt synthetische Testserien (Flugzeug-Silhouette mit Kennzeichen)."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H = 4000, 2667
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf",
         "/System/Library/Fonts/Supplied/Arial Bold.ttf", "DejaVuSans-Bold.ttf"]


def font(size):
    for f in FONTS:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def scene(reg, sunny=True, tilt=0.0, shift=0, blur=0.0, motion=0, livery=(30, 60, 160), view="side"):
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    # Himmel
    for y in range(int(H * 0.62)):
        t = y / (H * 0.62)
        c = (int(70 + 80 * t), int(130 + 70 * t), int(220 + 20 * t)) if sunny else \
            (int(170 + 20 * t), int(172 + 20 * t), int(178 + 20 * t))
        d.line([(0, y), (W, y)], fill=c)
    # Baumreihe, Gras, Piste
    rng = np.random.default_rng(1)
    for x in range(0, W, 40):
        h = int(rng.integers(60, 140))
        d.rectangle([x, int(H * 0.62) - h, x + 40, int(H * 0.62)], fill=(40, 80, 40) if sunny else (60, 75, 60))
    d.rectangle([0, int(H * 0.62), W, H], fill=(90, 150, 60) if sunny else (100, 120, 90))
    d.rectangle([0, int(H * 0.80), W, int(H * 0.86)], fill=(80, 80, 85) if sunny else (95, 95, 98))
    d.line([(0, int(H * 0.80)), (W, int(H * 0.80))], fill=(230, 230, 230), width=8)

    if view == "none":                      # kein Flugzeug: nur Landschaft
        return _finish(im, blur, motion, tilt)
    if view == "front":                     # Flugzeug von vorn: Rumpf mittig, Leitwerk oben, Flügel seitlich
        cx, cy = W // 2 + shift, int(H * 0.42)
        body = (245, 245, 245) if sunny else (190, 190, 192)
        d.polygon([(cx - 1500, cy + 40), (cx + 1500, cy + 40), (cx + 1500, cy + 90), (cx - 1500, cy + 90)], fill=body)
        d.polygon([(cx - 40, cy - 650), (cx + 40, cy - 650), (cx + 40, cy), (cx - 40, cy)], fill=livery)
        d.ellipse([cx - 230, cy - 230, cx + 230, cy + 230], fill=body)
        for ex in (cx - 700, cx + 700):
            d.ellipse([ex - 150, cy + 60, ex + 150, cy + 360], fill=(200, 200, 205))
        d.ellipse([cx - 90, cy - 120, cx + 90, cy - 20], fill=(40, 40, 50))
        return _finish(im, blur, motion, tilt)

    # Flugzeug
    ox = 450 + shift
    oy = int(H * 0.35)
    body = (245, 245, 245) if sunny else (190, 190, 192)
    shade = (150, 150, 160) if sunny else (160, 160, 162)
    d.rounded_rectangle([ox, oy, ox + 3000, oy + 340], radius=170, fill=body)
    d.rectangle([ox, oy + 230, ox + 3000, oy + 340], fill=shade)                 # Schatten unten
    d.polygon([(ox + 2550, oy + 20), (ox + 2900, oy - 600), (ox + 3080, oy - 600), (ox + 3000, oy + 60)], fill=livery)
    d.polygon([(ox + 1200, oy + 260), (ox + 1900, oy + 260), (ox + 1500, oy + 500)], fill=shade)  # Flügel
    d.rounded_rectangle([ox + 1250, oy + 330, ox + 1650, oy + 480], radius=60, fill=(200, 200, 205))  # Triebwerk
    for i in range(30):
        d.ellipse([ox + 400 + i * 65, oy + 110, ox + 430 + i * 65, oy + 150], fill=(40, 40, 50))
    d.rectangle([ox + 200, oy + 170, ox + 2700, oy + 200], fill=livery)
    d.line([(ox + 900, oy + 340), (ox + 900, oy + 560)], fill=(60, 60, 60), width=25)
    d.ellipse([ox + 860, oy + 540, ox + 940, oy + 620], fill=(20, 20, 20))
    f = font(95)
    d.text((ox + 2200, oy + 200), reg, font=f, fill=(20, 20, 30))
    return _finish(im, blur, motion, tilt)


def _finish(im, blur, motion, tilt):
    if blur > 0:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(im)
    if motion:
        k = np.zeros((1, motion), np.float32); k[:] = 1 / motion
        arr = cv2.filter2D(arr, -1, k)
    if tilt:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), tilt, 1.0)
        arr = cv2.warpAffine(arr, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    noise = np.random.default_rng(2).normal(0, 3, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def save(im, path, when):
    exif = im.getexif()
    sub = exif.get_ifd(0x8769)
    sub[0x9003] = when.strftime("%Y:%m:%d %H:%M:%S")
    sub[0x9291] = f"{when.microsecond // 10000:02d}"
    exif[0x8769] = sub
    im.save(path, "JPEG", quality=92, exif=exif)


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    t = datetime(2026, 12, 10, 11, 0, 0)
    # Serie 1: sonnig, Horizont 2° schief; Bild 3 am schärfsten, Bild 5 Kennzeichen angeschnitten
    series1 = [dict(blur=3), dict(blur=1.5), dict(blur=0), dict(motion=15), dict(blur=0, shift=900), dict(blur=0.8)]
    for i, kw in enumerate(series1):
        save(scene("D-AIBA", True, tilt=-2.0, **kw), out / f"IMG_{100 + i}.jpg", t + timedelta(seconds=0.4 * i))
    # Serie 2: 40 s später, bewölkt
    t2 = t + timedelta(seconds=40)
    for i, kw in enumerate([dict(blur=2), dict(blur=0), dict(blur=0.6), dict(motion=25)]):
        save(scene("HB-JCA", False, tilt=1.0, livery=(200, 20, 30), **kw), out / f"IMG_{200 + i}.jpg",
             t2 + timedelta(seconds=0.5 * i))
    # Serie 3: 3 s nach Serie 2, aber anderes Flugzeug (andere Lackierung)
    t3 = t2 + timedelta(seconds=4)
    for i, kw in enumerate([dict(blur=0), dict(blur=1.2), dict(blur=0, shift=-200)]):
        save(scene("OE-LBA", True, livery=(200, 20, 20), **kw), out / f"IMG_{300 + i}.jpg",
             t3 + timedelta(seconds=0.6 * i))
    # Serie 4: Flugzeug von vorn (→ specials), 1 min später
    t4 = t3 + timedelta(seconds=60)
    for i in range(2):
        save(scene("", True, view="front", shift=100 * i), out / f"IMG_{400 + i}.jpg", t4 + timedelta(seconds=0.5 * i))
    # Bild ohne Flugzeug (→ offtopic, nur mit YOLO erkennbar)
    save(scene("", True, view="none"), out / "IMG_500.jpg", t4 + timedelta(seconds=90))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "testdata")
