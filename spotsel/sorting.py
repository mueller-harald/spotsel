"""Einsortieren der Originale in Unterverzeichnisse (Modus ohne -o).

Die Dateien werden unverändert verschoben. Begleitdateien mit gleichem
Namensstamm (RAW, XMP-Sidecar, z. B. IMG_1234.CR3, IMG_1234.xmp,
IMG_1234.CR3.xmp) wandern mit. Vorhandene Dateien werden nie
überschrieben; bei Namensgleichheit wird _2, _3 … angehängt.
"""
from __future__ import annotations

from pathlib import Path

from .imageio import SUPPORTED

SELECTED, OFFTOPIC, SPECIALS, TRASH, UNSORTED = "selected", "offtopic", "specials", "trash", "unsorted"
CATEGORIES = (SELECTED, OFFTOPIC, SPECIALS, TRASH, UNSORTED)
READY = "ready"                         # korrigierte Kopien der Auswahl (keine Kategorie)
SORTED_DIRS = CATEGORIES + (READY,)       # beim nächsten Lauf nicht erneut einlesen


def is_sorted_path(path: Path, root: Path) -> bool:
    """Liegt die Datei bereits in einem Kategorie- oder ready-Verzeichnis unter ``root``?"""
    try:
        rel = path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return len(rel.parts) > 1 and rel.parts[0].lower() in SORTED_DIRS


def companions(path: Path) -> list[Path]:
    prefix = path.stem.lower() + "."
    return sorted(f for f in path.parent.iterdir()
                  if f.is_file() and f != path and f.name.lower().startswith(prefix)
                  and f.suffix.lower() not in SUPPORTED)


def move_to_category(path: Path, root: Path, category: str) -> Path:
    """Verschiebt ``path`` (samt Begleitdateien) nach root/category/<relativer Ordner>/."""
    dest_dir = root / category / path.parent.resolve().relative_to(root.resolve())
    dest_dir.mkdir(parents=True, exist_ok=True)
    files = [path] + companions(path)
    stem = path.stem

    def target(f: Path, suffix: str) -> Path:
        # gleiche Endung für alle Begleitdateien, damit sie zusammengehörig bleiben
        return dest_dir / (stem + suffix + f.name[len(stem):])

    n, suffix = 1, ""
    while any(target(f, suffix).exists() for f in files):
        n += 1
        suffix = f"_{n}"
    for f in files:
        f.rename(target(f, suffix))
    return target(path, suffix)


def ready_dir(original: Path, root: Path) -> Path:
    """root/selected/<Unterordner>/IMG.jpg → root/ready/<Unterordner>/ (wird angelegt)."""
    rel = original.parent.resolve().relative_to((root / SELECTED).resolve())
    d = root / READY / rel
    d.mkdir(parents=True, exist_ok=True)
    return d
