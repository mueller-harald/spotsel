"""Ablauf: analysieren → Serien bilden → OCR → bewerten → auswählen → korrigieren → speichern."""
from __future__ import annotations

import csv
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import correct, detect, grouping, metadata, registration, scoring
from .imageio import Photo, downscale, list_images, pil_to_bgr, read_taken

WORK_SIDE = 3200      # Analyseauflösung (JPEG wird per DCT-Skalierung schnell verkleinert geladen)
SMALL_SIDE = 1200


@dataclass
class Config:
    gap_seconds: float = 10.0
    min_similarity: float = 0.35
    per_object: int = 2
    second_min_ratio: float = 0.92
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2)   # Schärfe, Sonne, Kennzeichen
    ocr_mode: str = "top"          # "top" | "all" | "none"
    ocr_top_n: int = 5
    detector: str = "auto"
    yolo_model: str = "yolo11n.pt"
    level: bool = True
    max_level_angle: float = 8.0
    crop: bool = True
    aspect: str = "original"
    margin_x: float = 0.06
    margin_y: float = 0.10
    quality: int = 95
    reg_tags: list[str] = field(default_factory=lambda: list(metadata.DEFAULT_TAGS))
    workers: int = max(1, (os.cpu_count() or 2) - 1)
    dry_run: bool = False


# ---------------------------------------------------------------- Laden

def _load_work(path: Path, angle: float | None = None, max_side: int = WORK_SIDE) -> np.ndarray:
    im = Image.open(path)
    if im.format == "JPEG":
        im.draft("RGB", (max_side, max_side))
    im = ImageOps.exif_transpose(im)
    bgr = downscale(pil_to_bgr(im), max_side)[0]
    return correct.rotate_image(bgr, angle) if angle else bgr


def _scale_box(b, s):
    return tuple(int(round(v * s)) for v in b)


# ---------------------------------------------------------------- Phase 1: Analyse

def analyze(path: Path, cfg: Config) -> Photo:
    p = Photo(path=path, taken=read_taken(path))
    work = _load_work(path)
    p.work_size = (work.shape[1], work.shape[0])
    small, s = downscale(work, SMALL_SIDE)
    box_s, src = detect.detect_aircraft(small, cfg.detector, cfg.yolo_model)
    # Horizont zuerst geraderichten; alle weiteren Analysen laufen auf dem geraden Bild
    if cfg.level:
        a = correct.horizon_angle(small, box_s, cfg.max_level_angle)
        if a is not None and abs(a) >= 0.15:
            p.angle = a
            work = correct.rotate_image(work, a)
            small, s = downscale(work, SMALL_SIDE)
            box_s, src = detect.detect_aircraft(small, cfg.detector, cfg.yolo_model)
    p.bbox = _scale_box(box_s, 1 / s)            # in Arbeitsauflösung
    p.bbox_source = src
    p.sharpness = scoring.sharpness(work, p.bbox)
    p.sun = scoring.sun_score(small, box_s)
    p.signature = grouping.color_signature(small, box_s)
    return p


def ocr(p: Photo) -> Photo:
    work = _load_work(p.path, p.angle)
    r = registration.read_registration(work, p.bbox)
    if r:
        p.reg_text, p.reg_conf, p.reg_complete, p.reg_box = r.text, r.conf, r.complete, r.box
    return p


def _pmap(fn, items, workers):
    if workers <= 1 or len(items) <= 1:
        return [fn(i) for i in items]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items, chunksize=1))


class _Analyze:
    def __init__(self, cfg): self.cfg = cfg
    def __call__(self, path): return analyze(path, self.cfg)


# ---------------------------------------------------------------- Bewertung & Auswahl

def _group_registration(g: list[Photo]) -> str | None:
    votes = defaultdict(float)
    for p in g:
        if p.reg_text:
            votes[p.reg_text] += p.reg_conf
    if not votes:
        return None
    reg, w = max(votes.items(), key=lambda kv: kv[1])
    return reg if w >= 0.6 else None


def _rel_box(reg_box, bbox):
    bx, by, bw, bh = bbox
    rx, ry, rw, rh = reg_box
    return ((rx - bx) / bw, (ry - by) / bh, rw / bw, rh / bh)


def score_group(g: list[Photo], cfg: Config) -> None:
    """Score = Schärfe (relativ zur Serie) + Sonne + Kennzeichen; Abzug, wenn das Flugzeug angeschnitten ist.

    Das Kennzeichen-Kriterium hängt nicht nur davon ab, ob die OCR im
    jeweiligen Bild Erfolg hatte (das schwankt), sondern geometrisch davon,
    ob die Stelle, an der das Kennzeichen in den anderen Bildern der Serie
    gelesen wurde, vollständig im Bild liegt.
    """
    ws, wl, wr = cfg.weights
    smax = max(p.sharpness for p in g) or 1.0
    reg = _group_registration(g)
    rels = [_rel_box(p.reg_box, p.bbox) for p in g if p.reg_text == reg and p.reg_box]
    med = tuple(float(np.median([r[i] for r in rels])) for i in range(4)) if rels else None
    for p in g:
        W = p.work_size[0]
        bx, _, bw, _ = p.bbox
        p.cut_off = bx <= 0.005 * W or bx + bw >= 0.995 * W
        p.sharp_rel = p.sharpness / smax
        p.group_reg = reg
        if reg and p.reg_text == reg:
            rc = 1.0 if p.reg_complete >= 0.6 else p.reg_complete
        elif p.reg_text and reg:
            rc = 0.3 * p.reg_complete                # vermutlich verlesen / teilweise verdeckt
        elif reg and med:
            rx = bx + med[0] * bw
            inside = rx >= 0.005 * W and rx + med[2] * bw <= 0.995 * W
            rc = 0.9 if inside else 0.0              # nicht gelesen, liegt aber vollständig im Bild
        else:
            rc = 0.0
        p.reg_score = rc
        p.score = (ws * p.sharp_rel + wl * p.sun + wr * rc) * (0.75 if p.cut_off else 1.0)


def select(g: list[Photo], cfg: Config) -> list[Photo]:
    ranked = sorted(g, key=lambda p: p.score, reverse=True)
    chosen = [ranked[0]]
    if cfg.per_object >= 2:
        best = ranked[0]
        for p in ranked[1:]:
            if p.score < cfg.second_min_ratio * best.score:
                break
            if p.sharp_rel < 0.75 or p.cut_off:
                continue
            dt = abs((p.taken - best.taken).total_seconds())
            bx = best.bbox; pb = p.bbox
            moved = abs((pb[0] + pb[2] / 2) - (bx[0] + bx[2] / 2)) > 0.1 * bx[2]
            resized = abs(pb[2] - bx[2]) > 0.1 * bx[2]
            if dt >= 1.0 or moved or resized:      # nicht nahezu identisch
                chosen.append(p)
                break
    return chosen


# ---------------------------------------------------------------- Korrektur & Speichern

def process_output(p: Photo, reg: str | None, out_dir: Path, cfg: Config) -> tuple[Path, float | None]:
    im = ImageOps.exif_transpose(Image.open(p.path))
    full = pil_to_bgr(im)
    H, W = full.shape[:2]
    bbox = _scale_box(p.bbox, W / p.work_size[0])
    angle = p.angle
    if angle:
        full = correct.rotate_image(full, angle)
    valid = correct.valid_rect(W, H, angle)
    if cfg.crop and p.bbox_source != "fallback":
        aspect = correct.parse_aspect(cfg.aspect, W, H)
        x, y, w, h = correct.compute_crop(bbox, valid, aspect, cfg.margin_x, cfg.margin_y)
        full = full[y:y + h, x:x + w]
    elif angle is not None:
        x, y, w, h = valid
        full = full[y:y + h, x:x + w]

    name = f"{p.taken:%Y%m%d_%H%M%S}_{reg or 'unbekannt'}_{p.path.stem}.jpg"
    dst = out_dir / name
    i = 2
    while dst.exists():
        dst = out_dir / f"{Path(name).stem}_{i}.jpg"; i += 1
    rgb = Image.fromarray(cv2.cvtColor(full, cv2.COLOR_BGR2RGB))
    metadata.save_jpeg(rgb, p.path, dst, reg, cfg.quality, cfg.reg_tags)
    return dst, angle


# ---------------------------------------------------------------- Einstiegspunkte

def run_single(path: Path, out_dir: Path, cfg: Config, log=print) -> dict:
    p = analyze(path, cfg)
    if cfg.ocr_mode != "none":
        ocr(p)
    reg = p.reg_text if p.reg_conf >= 0.6 else None
    row = _row(p, reg, selected=True)
    if not cfg.dry_run:
        dst, angle = process_output(p, reg, out_dir, cfg)
        row.update(ausgabe=dst.name, winkel=f"{angle:.2f}" if angle is not None else "")
        log(f"{path.name} -> {dst.name}  (Kennzeichen: {reg or '–'}, Drehung: {row['winkel'] or '–'})")
    return row


def run_folder(folder: Path, out_dir: Path, cfg: Config, recursive: bool = False, log=print) -> list[dict]:
    files = [f for f in list_images(folder, recursive) if out_dir.resolve() not in f.resolve().parents]
    log(f"{len(files)} Bilder gefunden, analysiere …")
    photos = _pmap(_Analyze(cfg), files, cfg.workers)

    groups = grouping.group_photos(photos, cfg.gap_seconds, cfg.min_similarity)
    log(f"{len(groups)} Serien (Objekte) erkannt")

    # OCR: alle Bilder oder nur die vorläufig besten je Serie
    if cfg.ocr_mode != "none":
        todo = []
        for g in groups:
            score_group(g, cfg)
            ranked = sorted(g, key=lambda p: p.score, reverse=True)
            todo += ranked if cfg.ocr_mode == "all" else ranked[:cfg.ocr_top_n]
        log(f"Kennzeichen-OCR für {len(todo)} Bilder …")
        done = {d.path: d for d in _pmap(ocr, todo, cfg.workers)}
        photos = [done.get(p.path, p) for p in photos]
        # Serien mit OCR-Ergebnissen neu bilden (trennt z. B. zwei Flugzeuge kurz hintereinander)
        groups = grouping.group_photos(photos, cfg.gap_seconds, cfg.min_similarity)

    rows = []
    for gi, g in enumerate(groups):
        score_group(g, cfg)
        chosen = select(g, cfg)
        reg = g[0].group_reg
        for p in sorted(g, key=lambda p: p.taken):
            row = _row(p, reg, p in chosen)
            if p in chosen and not cfg.dry_run:
                dst, angle = process_output(p, reg, out_dir, cfg)
                row.update(ausgabe=dst.name, winkel=f"{angle:.2f}" if angle is not None else "")
            rows.append(row)
        log(f"  Serie {gi + 1:>3}: {len(g):>3} Bilder, Kennzeichen {reg or '–':<9} "
            f"→ {', '.join(p.path.name for p in chosen)}")
    return rows


def _row(p: Photo, reg, selected: bool) -> dict:
    return dict(serie=p.group + 1, datei=str(p.path.name), zeit=p.taken.isoformat(timespec="milliseconds"),
                kennzeichen=reg or "", ocr=p.reg_text or "", ocr_vollstaendig=f"{p.reg_complete:.2f}",
                kennz_kriterium=f"{p.reg_score:.2f}", angeschnitten="ja" if p.cut_off else "",
                schaerfe_rel=f"{p.sharp_rel:.3f}", sonne=f"{p.sun:.3f}",
                score=f"{p.score:.3f}", ausgewaehlt="ja" if selected else "",
                bbox_quelle=p.bbox_source, ausgabe="", winkel="")


def write_report(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(rows)
