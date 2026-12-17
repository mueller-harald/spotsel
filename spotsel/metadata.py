"""Speichern mit Metadaten; Kennzeichen als Stichwort/Titel eintragen.

Mit installiertem ExifTool (empfohlen) werden alle Metadaten des Originals
übernommen (EXIF, IPTC, XMP) und das Kennzeichen in die konfigurierten
Felder geschrieben. Ohne ExifTool: EXIF + ICC-Profil bleiben erhalten,
das Kennzeichen wird als XMP (dc:subject, dc:title) und als Windows-
Stichwort (XPKeywords) geschrieben.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image

# Standardfelder für das Kennzeichen (ExifTool-Syntax; "+" = an Liste anhängen)
DEFAULT_TAGS = ["XMP-dc:Subject+", "IPTC:Keywords+", "XMP-dc:Title", "IPTC:ObjectName"]

_ORIENTATION = 0x0112
_XPKEYWORDS = 0x9C9E


def exiftool_path() -> str | None:
    return shutil.which("exiftool")


def _xmp_packet(reg: str) -> bytes:
    r = escape(reg)
    return f"""<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/">
   <dc:subject><rdf:Bag><rdf:li>{r}</rdf:li></rdf:Bag></dc:subject>
   <dc:title><rdf:Alt><rdf:li xml:lang="x-default">{r}</rdf:li></rdf:Alt></dc:title>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>""".encode("utf-8")


def save_jpeg(img_rgb: Image.Image, src: Path, dst: Path, reg: str | None,
              quality: int = 95, tags: list[str] | None = None) -> None:
    with Image.open(src) as orig:
        exif = orig.getexif()
        icc = orig.info.get("icc_profile")
    exif[_ORIENTATION] = 1                       # Pixel sind bereits richtig gedreht
    et = exiftool_path()
    kwargs = dict(quality=quality, subsampling=0, exif=exif.tobytes())
    if icc:
        kwargs["icc_profile"] = icc
    if reg and not et:
        exif[_XPKEYWORDS] = (reg + "\x00").encode("utf-16-le")
        kwargs["exif"] = exif.tobytes()
        kwargs["xmp"] = _xmp_packet(reg)
    img_rgb.save(dst, "JPEG", **kwargs)

    if et:
        # XMP/IPTC des Originals übernehmen (EXIF hat PIL schon geschrieben)
        cmd = [et, "-q", "-q", "-overwrite_original", "-charset", "iptc=UTF8",
               "-tagsFromFile", str(src), "-XMP:all", "-IPTC:all", "--XMP-tiff:Orientation",
               "-IPTC:CodedCharacterSet=UTF8"]
        if reg:
            for t in tags or DEFAULT_TAGS:
                op = "+=" if t.endswith("+") else "="
                cmd.append(f"-{t.rstrip('+')}{op}{reg}")
        cmd.append(str(dst))
        subprocess.run(cmd, check=False)
