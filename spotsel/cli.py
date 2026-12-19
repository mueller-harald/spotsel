"""Kommandozeile:  python -m spotsel EINGABE [-o AUSGABE] [Optionen]"""
from __future__ import annotations

import argparse
from collections import Counter
import sys
from pathlib import Path

from . import __version__, metadata, registration
from .pipeline import Config, run_folder, run_single, write_report
from .sorting import CATEGORIES


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="spotsel",
        description="Wählt aus Serien von Flugzeugfotos die besten Bilder aus (Schärfe, Sonne, "
                    "Kennzeichen), richtet den Horizont gerade, croppt formatfüllend und schreibt "
                    "das Kennzeichen in die Metadaten. Ohne -o werden die Originale eines Ordners "
                    "in die Unterverzeichnisse selected, offtopic, specials, trash und unsorted "
                    "verschoben.")
    ap.add_argument("eingabe", type=Path, help="Bilddatei (nur Korrekturen) oder Verzeichnis")
    ap.add_argument("-o", "--output", type=Path,
                    help="Ausgabeverzeichnis für korrigierte Kopien der Auswahl. Ohne -o werden die "
                         "Originale im Eingabeordner einsortiert (verschoben, unverändert); "
                         "von den ausgewählten entsteht in ready/ zusätzlich eine korrigierte "
                         "Kopie *_korr.jpg.")
    ap.add_argument("-r", "--recursive", action="store_true", help="Unterverzeichnisse einbeziehen")

    g = ap.add_argument_group("Serien & Auswahl")
    g.add_argument("--gap", type=float, default=10.0, help="Sekunden Pause, ab der eine neue Serie beginnt (10)")
    g.add_argument("--per-object", type=int, choices=[1, 2], default=2, help="Bilder je Flugzeug (2)")
    g.add_argument("--weights", default="0.5,0.3,0.2", help="Gewichte Schärfe,Sonne,Kennzeichen")
    g.add_argument("--ocr", choices=["top", "all", "none"], default="top",
                   help="Kennzeichen (Claude) für die besten N je Serie (top), alle Bilder oder gar nicht")
    g.add_argument("--ocr-top", type=int, default=2, help="N für --ocr top (2)")
    g.add_argument("--ocr-model", default=registration.DEFAULT_MODEL,
                   help=f"Claude-Modell für die Kennzeichen ({registration.DEFAULT_MODEL}; günstiger: claude-haiku-5-5)")
    g.add_argument("--detector", choices=["auto", "yolo", "heuristic"], default="auto")
    g.add_argument("--yolo-model", default="yolo11n-seg.pt",
                   help="YOLO-Modell; ein Segmentierungsmodell (-seg) wird für die Ansichtserkennung gebraucht")

    e = ap.add_argument_group("Einsortieren")
    e.add_argument("--no-copy", action="store_true",
                   help="ohne -o keine korrigierte Kopie der ausgewählten Bilder in ready/ anlegen")
    e.add_argument("--no-specials", action="store_true",
                   help="Front-/Heck-/Bauchansichten nicht aussortieren")
    e.add_argument("--trash-sharp", type=float, default=0.7,
                   help="trash, wenn Schärfe unter diesem Anteil des schärfsten Serienbilds (0.7)")
    e.add_argument("--trash-score", type=float, default=0.5,
                   help="trash, wenn Score unter diesem Anteil des besten Serienbilds (0.5)")
    e.add_argument("--min-sharpness", type=float, default=0.0,
                   help="absolute Mindestschärfe, sonst trash – auch für die Auswahl (0 = aus); "
                        "Werte siehe Report-Spalte schaerfe_abs")

    k = ap.add_argument_group("Korrekturen")
    k.add_argument("--no-level", action="store_true", help="Horizont nicht geraderichten")
    k.add_argument("--max-angle", type=float, default=8.0, help="Max. Korrekturwinkel in Grad (8)")
    k.add_argument("--no-crop", action="store_true", help="nicht zuschneiden")
    k.add_argument("--aspect", default="original", help="Seitenverhältnis: original | 3:2 | 16:9 | frei")
    k.add_argument("--margin", type=float, default=0.06, help="Luft links/rechts relativ zur Flugzeuglänge (0.06)")
    k.add_argument("--margin-v", type=float, default=0.10, help="Mindestluft oben/unten (0.10)")
    k.add_argument("--quality", type=int, default=95, help="JPEG-Qualität (95)")

    m = ap.add_argument_group("Metadaten")
    m.add_argument("--reg-tag", action="append", metavar="TAG",
                   help=f"ExifTool-Feld für das Kennzeichen, mehrfach möglich; '+' = an Liste anhängen. "
                        f"Standard: {' '.join(metadata.DEFAULT_TAGS)}")

    ap.add_argument("-j", "--workers", type=int, default=None, help="parallele Prozesse")
    ap.add_argument("-n", "--dry-run", action="store_true", help="nur bewerten und Report schreiben")
    ap.add_argument("--version", action="version", version=f"spotsel {__version__}")
    return ap


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):   # Windows-Konsole/Umleitung: Sonderzeichen nicht fatal
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    a = build_parser().parse_args(argv)
    src: Path = a.eingabe
    out: Path | None = a.output
    if not src.exists():
        print(f"Nicht gefunden: {src}", file=sys.stderr)
        return 2
    if src.is_file() and out is None:
        print("Für eine einzelne Datei bitte ein Ausgabeverzeichnis mit -o angeben.", file=sys.stderr)
        return 2
    if out is not None:
        if src.is_dir() and out.resolve() == src.resolve():
            print("Das Ausgabeverzeichnis muss vom Eingabeverzeichnis verschieden sein.", file=sys.stderr)
            return 2
        out.mkdir(parents=True, exist_ok=True)

    cfg = Config(gap_seconds=a.gap, per_object=a.per_object,
                 weights=tuple(float(x) for x in a.weights.split(",")),
                 ocr_mode=a.ocr, ocr_top_n=a.ocr_top, ocr_model=a.ocr_model, detector=a.detector, yolo_model=a.yolo_model,
                 level=not a.no_level, max_level_angle=a.max_angle, crop=not a.no_crop,
                 aspect=a.aspect, margin_x=a.margin, margin_y=a.margin_v, quality=a.quality,
                 dry_run=a.dry_run, specials=not a.no_specials, corrected_copy=not a.no_copy, trash_sharp_rel=a.trash_sharp,
                 trash_score_rel=a.trash_score, min_sharpness=a.min_sharpness)
    if a.reg_tag:
        cfg.reg_tags = a.reg_tag
    if a.workers:
        cfg.workers = a.workers
    if cfg.ocr_mode != "none":
        why = registration.available(cfg.ocr_model)
        if why:
            print(f"Hinweis: Kennzeichen werden nicht gelesen – {why} (Einrichtung siehe README).")
            cfg.ocr_mode = "none"
    if not metadata.exiftool_path():
        print("Hinweis: ExifTool nicht gefunden – Kennzeichen wird nur als XMP/Windows-Stichwort "
              "geschrieben, IPTC entfällt.")

    if src.is_file():
        rows = [run_single(src, out, cfg)]
    else:
        rows = run_folder(src, out, cfg, recursive=a.recursive)
    report = (out if out is not None else src) / "spotsel_report.md"
    write_report(rows, report)
    if not rows:
        print("Keine (neuen) Bilder gefunden.")
    elif out is None:
        n = Counter(r["kategorie"] for r in rows)
        what = "würden verschoben" if a.dry_run else "verschoben"
        print(f"Fertig ({what}): " + ", ".join(f"{c} {n[c]}" for c in CATEGORIES if n[c]))
        print(f"Report: {report}")
    else:
        n_sel = sum(1 for r in rows if r["ausgewaehlt"])
        print(f"Fertig: {n_sel} Bilder ausgewählt, Report: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
