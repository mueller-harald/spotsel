# spotsel – Spotter-Bildauswahl

Wählt aus Serien von Flugzeugfotos (Seitenansicht, leicht von vorne, formatfüllend)
pro Flugzeug die 1–2 besten Bilder aus, richtet den Horizont gerade, schneidet
formatfüllend zu und schreibt das erkannte Kennzeichen in die Metadaten.

## Installation

1. Python 3.10 oder neuer
2. `pip install -r requirements.txt` (oder `pip install -e .`, dann gibt es den Befehl `spotsel`)
4. **Kennzeichen lesen mit Claude:** Zugang zur Claude-API (Console-Konto, getrennt von claude.ai,
   eigene Abrechnung): `ant auth login` im Browser anmelden, oder `ANTHROPIC_API_KEY` setzen.
   Ohne Zugang läuft spotsel trotzdem, nur ohne Kennzeichen.
   Kosten grob: ein Ausschnitt ≈ 1.500–3.000 Bild-Tokens; mit `claude-opus-5-5` (Standard) etwa
   1 Cent pro Bild, mit `--ocr-model claude-haiku-5-5` etwa 0,03 Cent. Gelesen werden je Serie
   nur die 2 vorläufig besten Bilder (`--ocr-top`).
5. **Empfohlen:** ExifTool (exiftool.org), damit alle Metadaten des Originals
   (EXIF, IPTC, XMP) übernommen werden und das Kennzeichen auch in IPTC landet.
6. **Empfohlen für echte Fotos:** `pip install ultralytics` – dann wird das Flugzeug
   per YOLO erkannt (beim ersten Lauf wird das Modell `yolo11n-seg.pt` heruntergeladen).
   Nur mit YOLO werden Bilder ohne Flugzeug erkannt (`offtopic`), und die Ansicht
   (Seite/Front/Bauch) wird aus dem Umriss zuverlässiger bestimmt.
   Ohne YOLO arbeitet eine Heuristik, die bei kontrastarmen Motiven
   (graues Flugzeug vor grauem Himmel) Teile des Flugzeugs übersehen kann.

## Verwendung

```bash
# Ordner einsortieren: Originale werden in Unterverzeichnisse verschoben,
# von der Auswahl entsteht zusätzlich eine korrigierte Kopie in ready/ (siehe unten)
python -m spotsel "D:\Spotting\2026-12-10 ZRH"

# ganzer Tag/Flughafen: Serien erkennen, je Flugzeug 1–2 Bilder auswählen und korrigiert kopieren
python -m spotsel "D:\Spotting\2026-12-10 ZRH" -o "D:\Spotting\Auswahl\2026-12-10 ZRH"

# nur bewerten, nichts schreiben (Report prüfen)
python -m spotsel ORDNER -o AUSGABE --dry-run

# Einzelbild: nur Korrekturen (Horizont, Zuschnitt, Kennzeichen)
python -m spotsel IMG_1234.jpg -o AUSGABE
```

### Einsortieren (ohne `-o`)

Die Originale werden **unverändert verschoben**, in Unterverzeichnisse des Eingabeordners
(nur die, die gebraucht werden):

| Verzeichnis | Inhalt |
|---|---|
| `selected` | die 1–2 besten Bilder je Flugzeug (Originale) |
| `offtopic` | Bilder ohne Flugzeug (nur mit YOLO erkennbar) |
| `specials` | Flugzeug nicht annähernd von der Seite: von vorn/hinten, von unten/oben, steile Schräglage |
| `trash` | unscharf (< 70 % der Schärfe des besten Serienbilds), sehr schlechter Score (< 50 % des besten) oder vom Bildrand angeschnitten |
| `unsorted` | alles Übrige: brauchbare, aber nicht ausgewählte Bilder, unlesbare Dateien |
| `ready` | korrigierte Kopien der Bilder aus `selected` (`*_korr.jpg`) |

- Von jedem Bild in `selected` entsteht in `ready` eine korrigierte Kopie (Horizont gerade,
  formatfüllend zugeschnitten, Kennzeichen in den Metadaten):
  `IMG_1234.jpg` → `IMG_1234_D-AIBA_korr.jpg`, ohne gelesenes Kennzeichen `IMG_1234_korr.jpg`.
  Das Original bleibt unverändert in `selected`; `--no-copy` schaltet die Kopie ab.
- Begleitdateien mit gleichem Namen (RAW, XMP, z. B. `IMG_1234.CR3`, `IMG_1234.xmp`) wandern mit.
- Nichts wird überschrieben; bei gleichem Namen wird `_2`, `_3` … angehängt.
- Mit `-r` bleibt die Ordnerstruktur erhalten (`selected/Unterordner/…`, `ready/Unterordner/…`); bereits
  einsortierte Bilder werden bei einem weiteren Lauf übersprungen.
- `--dry-run` zeigt nur im Report (`spotsel_report.md` im Eingabeordner), was wohin käme.
  Die Spalten `kategorie` und `grund` erklären jede Entscheidung.
- Findet YOLO in einem Bild kein Flugzeug, das Bild liegt aber zeitlich in einer Serie mit
  erkannten Flugzeugen, gilt es nicht als offtopic (meist angeschnitten oder verwischt → trash).
  In `specials` landet ein Bild ohne YOLO-Treffer nie; sieht sein Umriss nach Front- oder
  Bauchansicht aus (meist ein Vogel), kommt es nach `offtopic`.

### Korrigierte Kopien (mit `-o`)

Ergebnis im Ausgabeverzeichnis:

- `20261210_110000_D-AIBA_IMG_102.jpg` – Datum_Uhrzeit_Kennzeichen_Originalname
  (`unbekannt`, wenn kein Kennzeichen sicher gelesen wurde)
- `spotsel_report.md` – Markdown-Report: Übersicht je Kategorie, dann je Serie eine Tabelle
  aller Bilder mit Teilnoten, Score, Auswahl, Drehwinkel (leere Spalten werden weggelassen)

Die Originale werden nie verändert.

## Wichtige Optionen

| Option | Standard | Bedeutung |
|---|---|---|
| `--gap` | 10 | Sekunden Pause, ab der eine neue Serie (neues Flugzeug) beginnt |
| `--per-object` | 2 | 1 oder 2 Bilder je Flugzeug |
| `--weights` | 0.5,0.3,0.2 | Gewichtung Schärfe, Sonne, Kennzeichen |
| `--ocr` | top | Kennzeichen nur für die vorläufig besten je Serie lesen (`all` = alle, teurer; `none` = aus) |
| `--ocr-top` | 2 | wie viele je Serie bei `--ocr top` |
| `--ocr-model` | claude-opus-5-5 | Claude-Modell; günstiger: `claude-haiku-5-5` |
| `--aspect` | original | Seitenverhältnis des Zuschnitts: `original`, `3:2`, `16:9`, `frei` |
| `--margin` | 0.06 | Luft links/rechts, Anteil der Flugzeuglänge |
| `--max-angle` | 8 | größte Horizontkorrektur in Grad |
| `--no-level`, `--no-crop` | | Korrektur abschalten |
| `--no-copy` | | ohne `-o`: keine korrigierte Kopie in `ready` |
| `--no-specials` | | Front-/Heck-/Bauchansichten nicht aussortieren |
| `--trash-sharp` | 0.7 | trash unter diesem Anteil der Schärfe des schärfsten Serienbilds |
| `--trash-score` | 0.5 | trash unter diesem Anteil des besten Scores der Serie |
| `--min-sharpness` | 0 (aus) | absolute Mindestschärfe (Report-Spalte `schaerfe_abs`), gilt auch für die Auswahl |
| `--reg-tag` | siehe unten | Metadatenfeld(er) für das Kennzeichen, mehrfach angebbar |
| `-j` | CPU-Kerne − 1 | parallele Prozesse |

Kennzeichen-Felder (mit ExifTool): `XMP-dc:Subject+` und `IPTC:Keywords+` (Stichwort),
`XMP-dc:Title` und `IPTC:ObjectName` (Titel). Eigene Felder z. B. mit
`--reg-tag "XMP-dc:Subject+" --reg-tag "XMP-photoshop:Headline"`.
Ohne ExifTool: XMP dc:subject/dc:title und Windows-Stichwort (XPKeywords).

## So funktioniert es

1. **Flugzeug finden:** YOLO (falls installiert) oder Heuristik (Hintergrund ist in
   waagrechten Bändern gleichförmig, das Flugzeug bricht diese Bänder).
2. **Horizont:** lange, fast waagrechte Linien außerhalb des Flugzeugs (Horizont,
   Pistenkante, Gebäude). Ohne eindeutige Linien (Flugzeug vor blauem Himmel) wird nicht gedreht.
3. **Einordnen:** Bilder ohne Flugzeug (`offtopic`) und Front-/Heck-/Bauchansichten
   (`specials`) werden vorab herausgenommen. Die Ansicht wird aus dem Umriss bestimmt:
   Von der Seite ragt das Seitenleitwerk an *einem* Ende nach oben, von vorn steht es in
   der Mitte und beide Flügelspitzen sind niedrig; von unten ist der Umriss kaum breiter als hoch.
4. **Serien:** Sortierung nach EXIF-Aufnahmezeit (inkl. Zehntelsekunden). Neue Serie bei
   einer Pause > `--gap`, bei deutlich anderer Lackierung oder sicher anderem Kennzeichen.
5. **Bewertung**
   - Schärfe: Kantensteilheit auf dem Flugzeug, relativ zum schärfsten Bild der Serie
   - Sonne: Kontrast und Lichter auf dem Flugzeug, Farbsättigung, blauer Himmel; Gegenlicht wird abgewertet
   - Kennzeichen: von Claude gelesen (nur wenn vollständig lesbar, nie geraten; dazu die Lage im Bild);
     die Serie „stimmt ab“. Bilder, in denen es nicht gelesen wurde, bekommen fast volle Punkte, wenn die Stelle des
     Kennzeichens vollständig im Bild liegt
   - Abzug, wenn das Flugzeug vom Bildrand angeschnitten ist
6. **Auswahl:** bestes Bild; ein zweites nur, wenn es fast gleich gut ist und sich
   sichtbar unterscheidet (nicht das Nachbarbild derselben Sekunde).
7. **Zuschnitt:** Flugzeug + Rand links/rechts im gewählten Seitenverhältnis,
   ohne die durch die Drehung entstehenden Ecken.

## Grenzen der Version 0.1

- JPEG, TIFF, PNG – keine RAW-Dateien
- Heuristik-Erkennung ohne YOLO bei grau-in-grau-Motiven unvollständig
- Kennzeichen brauchen Internet und die Claude-API; ein nur halb sichtbares Kennzeichen
  (z. B. nur „GWL“ auf der Bugfahrwerksklappe) wird bewusst nicht ergänzt
- Getestet mit synthetischen Testserien (`tests/make_testset.py`), noch nicht mit echten Spotterfotos;
  die Schwellen für trash und specials müssen an echten Bildern noch justiert werden
