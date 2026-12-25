"""Metin dosyalarında satır sonu farkından (LF/CRLF) etkilenmeyen SHA-256 özeti.

Git, Windows ve Mac'te aynı CSV'yi farklı satır sonlarıyla yazabilir; içerik
aynıysa özet de aynı çıkmalıdır.
"""
import hashlib
from pathlib import Path

METIN = {".csv", ".json", ".md", ".py"}


def ozet(path):
    content = Path(path).read_bytes()
    if Path(path).suffix.lower() in METIN:
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()
