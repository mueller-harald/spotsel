"""Ablauf: analysieren → einordnen → Serien bilden → OCR → bewerten → auswählen → korrigieren/einsortieren."""
from __future__ import annotations

import os
from collections import Counter, defaultdict
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import correct, detect, grouping, metadata, registration, scoring, sorting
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
    ocr_top_n: int = 2
    ocr_model: str = registration.DEFAULT_MODEL
    detector: str = "auto"
    yolo_model: str = "yolo11n-seg.pt"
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
    # Einordnung
    specials: bool = True              # Front-/Heck-/Bauchansichten nach "specials"
    min_side_aspect: float = 1.5       # Umriss schmaler (Breite/Höhe) → Ansicht von unten/oben
    trash_sharp_rel: float = 0.7       # Schärfe unter diesem Anteil des schärfsten Serienbilds → trash
    trash_score_rel: float = 0.5       # Score unter diesem Anteil des besten Serienbilds → trash
    min_sharpness: float = 0.0         # absolute Mindestschärfe (0 = aus), siehe Report "schaerfe_abs"
    corrected_copy: bool = True        # ohne -o: korrigierte Kopie der Auswahl in ready/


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
    det = detect.detect_aircraft(small, cfg.detector, cfg.yolo_model)
    # Horizont zuerst geraderichten; alle weiteren Analysen laufen auf dem geraden Bild
    if cfg.level and det.source != "fallback":
        a = correct.horizon_angle(small, det.box, cfg.max_level_angle)
        if a is not None and abs(a) >= 0.15:
            p.angle = a
            work = correct.rotate_image(work, a)
            small, s = downscale(work, SMALL_SIDE)
            det = detect.detect_aircraft(small, cfg.detector, cfg.yolo_model)
    box_s, src = det.box, det.source
    p.bbox = _scale_box(box_s, 1 / s)            # in Arbeitsauflösung
    p.bbox_source = src
    p.aircraft = det.aircraft
    if src != "fallback":
        p.view, p.view_info = detect.classify_view(det.mask, box_s, cfg.min_side_aspect)
    p.sharpness = scoring.sharpness(work, p.bbox)
    p.sun = scoring.sun_score(small, box_s)
    p.signature = grouping.color_signature(small, box_s)
    return p


def ocr(p: Photo, cfg: Config) -> Photo:
    work = _load_work(p.path, p.angle)
    r = registration.read_registration(work, p.bbox, cfg.ocr_model)
    if r:
        p.reg_text, p.reg_conf, p.reg_complete, p.reg_box = r.text, r.conf, r.complete, r.box
    return p


def _pmap(fn, items, workers):
    if workers <= 1 or len(items) <= 1:
        return [fn(i) for i in items]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items, chunksize=1))


class _Ocr:
    def __init__(self, cfg): self.cfg = cfg

    def __call__(self, p):
        return ocr(p, self.cfg)


class _Analyze:
    def __init__(self, cfg): self.cfg = cfg

    def __call__(self, path):
        try:
            return analyze(path, self.cfg)
        except Exception as e:                 # defekte Datei o. Ä.: nicht den ganzen Lauf abbrechen
            p = Photo(path=path, taken=read_taken(path))
            p.error = f"{type(e).__name__}: {e}"
            return p


# ---------------------------------------------------------------- Einordnung

def _preload_yolo(cfg: Config, log=print) -> None:
    """Modell einmal im Hauptprozess laden (lädt es ggf. herunter), bevor die Worker starten –
    sonst laden mehrere Prozesse gleichzeitig herunter und einzelne fallen still auf die Heuristik zurück."""
    if cfg.detector in ("auto", "yolo") and not detect.yolo_available(cfg.yolo_model):
        log("Hinweis: YOLO nicht verfügbar – Heuristik wird verwendet, "
            "Bilder ohne Flugzeug werden nicht als offtopic erkannt.")


def _rescue_missed_aircraft(photos: list[Photo], cfg: Config) -> None:
    """Findet YOLO in einem Bild kein Flugzeug, liegt es aber zeitlich innerhalb einer Serie
    mit erkannten Flugzeugen (z. B. angeschnitten, stark verwischt), gilt es nicht als offtopic,
    sondern läuft normal mit (landet dann meist in trash). In specials kommt es nie (siehe pre_categorize)."""
    hits = sorted(p.taken for p in photos if p.aircraft)
    for p in photos:
        if p.aircraft is False:
            p.yolo_miss = True
            if any(abs((t - p.taken).total_seconds()) <= cfg.gap_seconds for t in hits):
                p.aircraft = None

def pre_categorize(p: Photo, cfg: Config) -> None:
    """Kategorien, die ohne Serienvergleich feststehen: offtopic, specials (und Lesefehler)."""
    if p.error:
        p.category, p.reason = sorting.UNSORTED, f"Fehler: {p.error}"
    elif p.aircraft is False:
        p.category, p.reason = sorting.OFFTOPIC, "kein Flugzeug erkannt (YOLO)"
    elif p.bbox_source == "fallback":            # ohne YOLO nicht sicher entscheidbar
        p.category, p.reason = sorting.UNSORTED, "kein Flugzeug gefunden (ohne YOLO unsicher)"
    elif cfg.specials and p.view in (detect.VIEW_FRONT, detect.VIEW_STEEP):
        if p.yolo_miss:
            # Ansicht nur aus dem Heuristik-Umriss: ein kompakter Fleck ohne YOLO-Treffer ist
            # meist ein Vogel o. Ä., kein Flugzeug von unten/vorn → nie specials
            p.category, p.reason = sorting.OFFTOPIC, f"kein Flugzeug erkannt (YOLO), Umriss {p.view}"
        else:
            p.category, p.reason = sorting.SPECIALS, f"Ansicht {p.view}"


def categorize_group(g: list[Photo], chosen: list[Photo], cfg: Config) -> None:
    best = max(p.score for p in g) or 1.0
    for p in g:
        too_soft = cfg.min_sharpness > 0 and p.sharpness < cfg.min_sharpness
        if p in chosen and not too_soft:
            p.category, p.reason = sorting.SELECTED, ""
            continue
        reasons = []
        if too_soft:
            reasons.append(f"Schärfe {p.sharpness:.0f} < {cfg.min_sharpness:.0f}")
        if p.sharp_rel < cfg.trash_sharp_rel:
            reasons.append(f"unscharf ({p.sharp_rel:.0%} der Serie)")
        if p.score < cfg.trash_score_rel * best:
            reasons.append(f"Score {p.score / best:.0%} des besten")
        if p.cut_off:
            reasons.append("angeschnitten")
        if reasons:
            p.category, p.reason = sorting.TRASH, ", ".join(reasons)
        else:
            p.category, p.reason = sorting.UNSORTED, "brauchbar, nicht ausgewählt"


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

def process_output(p: Photo, reg: str | None, out_dir: Path, cfg: Config,
                   name: str | None = None) -> tuple[Path, float | None]:
    """Korrigiert (Horizont, Zuschnitt) und speichert als neue JPEG-Datei; vorhandene Dateien
    (auch das Original) werden nie überschrieben."""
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

    name = name or f"{p.taken:%Y%m%d_%H%M%S}_{reg or 'unbekannt'}_{p.path.stem}.jpg"
    dst = out_dir / name
    i = 2
    while dst.exists() or dst.resolve() == p.path.resolve():
        dst = out_dir / f"{Path(name).stem}_{i}.jpg"; i += 1
    rgb = Image.fromarray(cv2.cvtColor(full, cv2.COLOR_BGR2RGB))
    metadata.save_jpeg(rgb, p.path, dst, reg, cfg.quality, cfg.reg_tags)
    return dst, angle


# ---------------------------------------------------------------- Einstiegspunkte

def run_single(path: Path, out_dir: Path, cfg: Config, log=print) -> dict:
    p = analyze(path, cfg)
    if cfg.ocr_mode != "none":
        ocr(p, cfg)
    reg = p.reg_text if p.reg_conf >= 0.6 else None
    row = _row(p, reg, selected=True)
    if not cfg.dry_run:
        dst, angle = process_output(p, reg, out_dir, cfg)
        row.update(ausgabe=dst.name, winkel=f"{angle:.2f}" if angle is not None else "")
        log(f"{path.name} -> {dst.name}  (Kennzeichen: {reg or '–'}, Drehung: {row['winkel'] or '–'})")
    return row


def run_folder(folder: Path, out_dir: Path | None, cfg: Config, recursive: bool = False,
               log=print) -> list[dict]:
    """Ohne ``out_dir`` werden die Originale in Unterverzeichnisse von ``folder`` einsortiert."""
    files = list_images(folder, recursive)
    if out_dir is not None:
        files = [f for f in files if out_dir.resolve() not in f.resolve().parents]
    else:
        files = [f for f in files if not sorting.is_sorted_path(f, folder)]
    log(f"{len(files)} Bilder gefunden, analysiere …")
    _preload_yolo(cfg, log)
    photos = _pmap(_Analyze(cfg), files, cfg.workers)
    _rescue_missed_aircraft(photos, cfg)
    for p in photos:
        pre_categorize(p, cfg)
    pre = [p for p in photos if p.category]          # offtopic, specials, Lesefehler
    cands = [p for p in photos if not p.category]
    n_off = sum(p.category == sorting.OFFTOPIC for p in photos)
    n_spec = sum(p.category == sorting.SPECIALS for p in photos)
    if n_off or n_spec:
        log(f"{n_off} ohne Flugzeug (offtopic), {n_spec} Front-/Heck-/Bauchansichten (specials)")

    groups = grouping.group_photos(cands, cfg.gap_seconds, cfg.min_similarity)
    log(f"{len(groups)} Serien (Objekte) erkannt")

    # OCR: alle Bilder oder nur die vorläufig besten je Serie
    if cfg.ocr_mode != "none" and groups:
        todo = []
        for g in groups:
            score_group(g, cfg)
            ranked = sorted(g, key=lambda p: p.score, reverse=True)
            todo += ranked if cfg.ocr_mode == "all" else ranked[:cfg.ocr_top_n]
        log(f"Kennzeichen lesen (Claude) für {len(todo)} Bilder …")
        done = {d.path: d for d in _pmap(_Ocr(cfg), todo, cfg.workers)}
        cands = [done.get(p.path, p) for p in cands]
        # Serien mit OCR-Ergebnissen neu bilden (trennt z. B. zwei Flugzeuge kurz hintereinander)
        groups = grouping.group_photos(cands, cfg.gap_seconds, cfg.min_similarity)

    for gi, g in enumerate(groups):
        score_group(g, cfg)
        chosen = select(g, cfg)
        categorize_group(g, chosen, cfg)
        sel = [p for p in g if p.category == sorting.SELECTED]
        log(f"  Serie {gi + 1:>3}: {len(g):>3} Bilder, Kennzeichen {g[0].group_reg or '–':<9} "
            f"→ {', '.join(p.path.name for p in sel) or '(keins, alle zu unscharf)'}")

    everything = sorted(cands + pre, key=lambda p: (p.taken, p.path.name))
    rows = []
    for p in everything:
        row = _row(p, p.group_reg, p.category == sorting.SELECTED)
        if not cfg.dry_run:
            if out_dir is not None:
                if p.category == sorting.SELECTED:
                    dst, angle = process_output(p, p.group_reg, out_dir, cfg)
                    row.update(ausgabe=dst.name, winkel=f"{angle:.2f}" if angle is not None else "")
            else:
                dst = sorting.move_to_category(p.path, folder, p.category)
                row.update(ausgabe=str(dst.relative_to(folder)))
                if p.category == sorting.SELECTED and cfg.corrected_copy:
                    p.path = dst                      # Original liegt jetzt in selected/
                    copy, angle = process_output(p, p.group_reg, sorting.ready_dir(dst, folder), cfg,
                                                 name=corrected_name(dst, p.group_reg))
                    row.update(korrigiert=str(copy.relative_to(folder)),
                               winkel=f"{angle:.2f}" if angle is not None else "")
        rows.append(row)
    return rows


def corrected_name(original: Path, reg: str | None) -> str:
    """IMG_1234.jpg → IMG_1234_D-AIBA_korr.jpg (ohne gelesenes Kennzeichen: IMG_1234_korr.jpg).
    Beginnt mit dem Originalnamen; landet in ready/ mit derselben Unterordner-Struktur wie selected/."""
    return f"{original.stem}_{reg}_korr.jpg" if reg else f"{original.stem}_korr.jpg"


def _row(p: Photo, reg, selected: bool) -> dict:
    return dict(serie=p.group + 1 if p.group >= 0 else "", datei=str(p.path.name), zeit=p.taken.isoformat(timespec="milliseconds"),
                kennzeichen=reg or "", ocr=p.reg_text or "", ocr_vollstaendig=f"{p.reg_complete:.2f}",
                kennz_kriterium=f"{p.reg_score:.2f}", angeschnitten="ja" if p.cut_off else "",
                schaerfe_rel=f"{p.sharp_rel:.3f}", sonne=f"{p.sun:.3f}",
                score=f"{p.score:.3f}", ausgewaehlt="ja" if selected else "",
                kategorie=p.category, grund=p.reason, ansicht=p.view, ansicht_messung=p.view_info,
                schaerfe_abs=f"{p.sharpness:.0f}",
                bbox_quelle=p.bbox_source, ausgabe="", korrigiert="", winkel="")


def _md_cell(v) -> str:
    return str(v).replace("|", "\\|").replace("\n", " ")


def _md_table(rows: list[dict], skip: tuple[str, ...] = ()) -> list[str]:
    """Markdown-Tabelle; Spalten, die in allen Zeilen leer sind, entfallen."""
    cols = [c for c in rows[0] if c not in skip and any(r[c] not in ("", None) for r in rows)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(_md_cell(r[c]) for c in cols) + " |" for r in rows]
    return lines


def write_report(rows: list[dict], path: Path) -> None:
    """Report als Markdown: Übersicht, eine Tabelle je Serie, dann die Bilder ohne Serie."""
    if not rows:
        return
    n = Counter(r["kategorie"] for r in rows)
    lines = ["# spotsel-Report",
             "",
             f"Erstellt: {datetime.now():%Y-%m-%d %H:%M} · {len(rows)} Bilder",
             "",
             "| Kategorie | Anzahl |", "|---|---|"]
    order = [c for c in sorting.CATEGORIES if n[c]] + sorted(c for c in n if c not in sorting.CATEGORIES)
    lines += [f"| {c or '–'} | {n[c]} |" for c in order]
    series: dict[int, list[dict]] = defaultdict(list)
    rest = []
    for r in rows:
        (series[r["serie"]] if r["serie"] != "" else rest).append(r)
    for nr in sorted(series):
        g = series[nr]
        reg = next((r["kennzeichen"] for r in g if r["kennzeichen"]), "") or "–"
        sel = [r["datei"] for r in g if r["ausgewaehlt"]]
        lines += ["", f"## Serie {nr} · {reg} · {len(g)} Bilder", "",
                  f"Ausgewählt: {', '.join(sel) if sel else '(keins)'}", ""]
        lines += _md_table(g, skip=("serie", "kennzeichen"))   # stehen in der Überschrift
    if rest:
        lines += ["", f"## Ohne Serie · {len(rest)} Bilder", ""]
        lines += _md_table(rest, skip=("serie",))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
