# spotsel – Spotter-Bildauswahl

Wählt aus Serien von Flugzeugfotos (Seitenansicht, leicht von vorne, formatfüllend)
pro Flugzeug die 1–2 besten Bilder aus, richtet den Horizont gerade, schneidet
formatfüllend zu und schreibt das erkannte Kennzeichen in die Metadaten.

## Installation

1. Python 3.10 oder neuer
2. `pip install -r requirements.txt` (oder `pip install -e .`, dann gibt es den Befehl `spotsel`)
3. **Tesseract-OCR** installieren
   - Windows: Installer von UB Mannheim (github.com/UB-Mannheim/tesseract), Pfad zu `tesseract.exe` in PATH aufnehmen
   - macOS: `brew install tesseract`
   - Linux: `sudo apt install tesseract-ocr`
4. **Empfohlen:** ExifTool (exiftool.org), damit alle Metadaten des Originals
   (EXIF, IPTC, XMP) übernommen werden und das Kennzeichen auch in IPTC landet.
5. **Empfohlen für echte Fotos:** `pip install ultralytics` – dann wird das Flugzeug
   per YOLO erkannt (beim ersten Lauf wird das Modell `yolo11n.pt` heruntergeladen).
   Ohne YOLO arbeitet eine Heuristik, die bei kontrastarmen Motiven
   (graues Flugzeug vor grauem Himmel) Teile des Flugzeugs übersehen kann.

## Verwendung

```bash
# ganzer Tag/Flughafen: Serien erkennen, je Flugzeug 1–2 Bilder auswählen und korrigieren
python -m spotsel "D:\Spotting\2026-12-10 ZRH" -o "D:\Spotting\Auswahl\2026-12-10 ZRH"

# nur bewerten, nichts schreiben (Report prüfen)
python -m spotsel ORDNER -o AUSGABE --dry-run

# Einzelbild: nur Korrekturen (Horizont, Zuschnitt, Kennzeichen)
python -m spotsel IMG_1234.jpg -o AUSGABE
```

Ergebnis im Ausgabeverzeichnis:

- `20261210_110000_D-AIBA_IMG_102.jpg` – Datum_Uhrzeit_Kennzeichen_Originalname
  (`unbekannt`, wenn kein Kennzeichen sicher gelesen wurde)
- `spotsel_report.csv` – alle Bilder mit Serie, Teilnoten, Score, Auswahl, Drehwinkel
  (Semikolon-getrennt, öffnet direkt in Excel)

Die Originale werden nie verändert.

## Wichtige Optionen

| Option | Standard | Bedeutung |
|---|---|---|
| `--gap` | 10 | Sekunden Pause, ab der eine neue Serie (neues Flugzeug) beginnt |
| `--per-object` | 2 | 1 oder 2 Bilder je Flugzeug |
| `--weights` | 0.5,0.3,0.2 | Gewichtung Schärfe, Sonne, Kennzeichen |
| `--ocr` | top | OCR nur für die 5 vorläufig besten je Serie (`all` = alle, langsamer) |
| `--aspect` | original | Seitenverhältnis des Zuschnitts: `original`, `3:2`, `16:9`, `frei` |
| `--margin` | 0.06 | Luft links/rechts, Anteil der Flugzeuglänge |
| `--max-angle` | 8 | größte Horizontkorrektur in Grad |
| `--no-level`, `--no-crop` | | Korrektur abschalten |
| `--reg-tag` | siehe unten | Metadatenfeld(er) für das Kennzeichen, mehrfach angebbar |
| `-j` | CPU-Kerne − 1 | parallele Prozesse |

Kennzeichen-Felder (mit ExifTool): `XMP-dc:Subject+` und `IPTC:Keywords+` (Stichwort),
`XMP-dc:Title` und `IPTC:ObjectName` (Titel). Eigene Felder z. B. mit
`--reg-tag "XMP-dc:Subject+" --reg-tag "XMP-photoshop:Headline"`.
Ohne ExifTool: XMP dc:subject/dc:title und Windows-Stichwort (XPKeywords).

## So funktioniert es

1. **Serien:** Sortierung nach EXIF-Aufnahmezeit (inkl. Zehntelsekunden). Neue Serie bei
   einer Pause > `--gap`, bei deutlich anderer Lackierung oder sicher anderem Kennzeichen.
2. **Flugzeug finden:** YOLO (falls installiert) oder Heuristik (Hintergrund ist in
   waagrechten Bändern gleichförmig, das Flugzeug bricht diese Bänder).
3. **Horizont:** lange, fast waagrechte Linien außerhalb des Flugzeugs (Horizont,
   Pistenkante, Gebäude). Ohne eindeutige Linien (Flugzeug vor blauem Himmel) wird nicht gedreht.
4. **Bewertung**
   - Schärfe: Kantensteilheit auf dem Flugzeug, relativ zum schärfsten Bild der Serie
   - Sonne: Kontrast und Lichter auf dem Flugzeug, Farbsättigung, blauer Himmel; Gegenlicht wird abgewertet
   - Kennzeichen: per OCR gelesen und gegen ICAO-Präfixe geprüft; die Serie „stimmt ab“.
     Bilder, in denen die OCR scheiterte, bekommen fast volle Punkte, wenn die Stelle des
     Kennzeichens vollständig im Bild liegt
   - Abzug, wenn das Flugzeug vom Bildrand angeschnitten ist
5. **Auswahl:** bestes Bild; ein zweites nur, wenn es fast gleich gut ist und sich
   sichtbar unterscheidet (nicht das Nachbarbild derselben Sekunde).
6. **Zuschnitt:** Flugzeug + Rand links/rechts im gewählten Seitenverhältnis,
   ohne die durch die Drehung entstehenden Ecken.

## Grenzen der Version 0.1

- JPEG, TIFF, PNG – keine RAW-Dateien
- Heuristik-Erkennung ohne YOLO bei grau-in-grau-Motiven unvollständig
- OCR liest Kennzeichen in Standardschrift zuverlässig; Spezial-Lackierungen,
  sehr kleine oder schräge Schrift nicht immer
- Getestet mit synthetischen Testserien (`tests/make_testset.py`), noch nicht mit echten Spotterfotos
