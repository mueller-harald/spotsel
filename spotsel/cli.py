"""Kommandozeile:  python -m spotsel EINGABE -o AUSGABE [Optionen]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__, metadata
from .pipeline import Config, run_folder, run_single, write_report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="spotsel",
        description="Wählt aus Serien von Flugzeugfotos die besten Bilder aus (Schärfe, Sonne, "
                    "Kennzeichen), richtet den Horizont gerade, croppt formatfüllend und schreibt "
                    "das Kennzeichen in die Metadaten.")
    ap.add_argument("eingabe", type=Path, help="Bilddatei (nur Korrekturen) oder Verzeichnis")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Ausgabeverzeichnis (separat)")
    ap.add_argument("-r", "--recursive", action="store_true", help="Unterverzeichnisse einbeziehen")

    g = ap.add_argument_group("Serien & Auswahl")
    g.add_argument("--gap", type=float, default=10.0, help="Sekunden Pause, ab der eine neue Serie beginnt (10)")
    g.add_argument("--per-object", type=int, choices=[1, 2], default=2, help="Bilder je Flugzeug (2)")
    g.add_argument("--weights", default="0.5,0.3,0.2", help="Gewichte Schärfe,Sonne,Kennzeichen")
    g.add_argument("--ocr", choices=["top", "all", "none"], default="top",
                   help="OCR für die besten N je Serie (top), alle Bilder oder gar nicht")
    g.add_argument("--ocr-top", type=int, default=5, help="N für --ocr top (5)")
    g.add_argument("--detector", choices=["auto", "yolo", "heuristic"], default="auto")
    g.add_argument("--yolo-model", default="yolo11n.pt")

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
    a = build_parser().parse_args(argv)
    src: Path = a.eingabe
    out: Path = a.output
    if not src.exists():
        print(f"Nicht gefunden: {src}", file=sys.stderr)
        return 2
    if src.is_dir() and out.resolve() == src.resolve():
        print("Das Ausgabeverzeichnis muss vom Eingabeverzeichnis verschieden sein.", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)

    cfg = Config(gap_seconds=a.gap, per_object=a.per_object,
                 weights=tuple(float(x) for x in a.weights.split(",")),
                 ocr_mode=a.ocr, ocr_top_n=a.ocr_top, detector=a.detector, yolo_model=a.yolo_model,
                 level=not a.no_level, max_level_angle=a.max_angle, crop=not a.no_crop,
                 aspect=a.aspect, margin_x=a.margin, margin_y=a.margin_v, quality=a.quality,
                 dry_run=a.dry_run)
    if a.reg_tag:
        cfg.reg_tags = a.reg_tag
    if a.workers:
        cfg.workers = a.workers
    if not metadata.exiftool_path():
        print("Hinweis: ExifTool nicht gefunden – Kennzeichen wird nur als XMP/Windows-Stichwort "
              "geschrieben, IPTC entfällt.")

    if src.is_file():
        rows = [run_single(src, out, cfg)]
    else:
        rows = run_folder(src, out, cfg, recursive=a.recursive)
    write_report(rows, out / "spotsel_report.csv")
    n_sel = sum(1 for r in rows if r["ausgewaehlt"])
    print(f"Fertig: {n_sel} Bilder ausgewählt, Report: {out / 'spotsel_report.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
