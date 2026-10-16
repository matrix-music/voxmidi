"""Draw the VoxMIDI icon and write voxmidi/ui/assets/voxmidi.ico (+ a 256 px PNG).

The mark is the one in the app's top bar: a red circle with a single sine stroke. From
32 px up it sits on a dark rounded tile; the small sizes are the bare mark so they stay
readable in title bars and file lists.

    python tools/make_icon.py
"""

from __future__ import annotations

import os
import struct
import sys

from PyQt6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QGuiApplication, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "voxmidi", "ui", "assets")
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)

RED, RED_DARK = QColor("#f0525f"), QColor("#cf3446")
TILE_TOP, TILE_BOTTOM = QColor("#34363c"), QColor("#1b1c1f")


def draw(size: int) -> QImage:
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = float(size)
    tile = size >= 32
    if tile:
        g = QLinearGradient(0, 0, 0, s)
        g.setColorAt(0.0, TILE_TOP)
        g.setColorAt(1.0, TILE_BOTTOM)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(g)
        p.drawRoundedRect(QRectF(0.5, 0.5, s - 1, s - 1), s * 0.22, s * 0.22)
        d = s * 0.66
    else:
        d = s - 1.0
    c = QPointF(s / 2.0, s / 2.0)
    circle = QRectF(c.x() - d / 2, c.y() - d / 2, d, d)
    rg = QRadialGradient(QPointF(c.x() - d * 0.2, c.y() - d * 0.25), d * 0.85)
    rg.setColorAt(0.0, RED)
    rg.setColorAt(1.0, RED_DARK)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(rg)
    p.drawEllipse(circle)
    # the sine stroke, as in the top-bar mark
    pen = QPen(QColor("#ffffff"), max(1.4, d * 0.095))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    x0, x1, cy, a = circle.left() + d * 0.2, circle.right() - d * 0.2, c.y(), d * 0.21
    w = x1 - x0
    path = QPainterPath(QPointF(x0, cy))
    path.cubicTo(x0 + w * 0.17, cy - a * 1.55, x0 + w * 0.33, cy - a * 1.55, x0 + w * 0.5, cy)
    path.cubicTo(x0 + w * 0.67, cy + a * 1.55, x0 + w * 0.83, cy + a * 1.55, x1, cy)
    p.drawPath(path)
    p.end()
    return img


def png_bytes(img: QImage) -> bytes:
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return bytes(ba)


def write_ico(path: str, images: list[tuple[int, bytes]]) -> None:
    """ICO with PNG-compressed entries (Windows Vista and later read these at every size)."""
    header = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries, blobs = b"", b""
    for size, data in images:
        dim = 0 if size >= 256 else size          # 0 means 256 in the ICO directory
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset)
        blobs += data
        offset += len(data)
    with open(path, "wb") as f:
        f.write(header + entries + blobs)


def main() -> None:
    app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])  # noqa: F841 (QImage text/fonts need it)
    os.makedirs(OUT, exist_ok=True)
    images = [(n, png_bytes(draw(n))) for n in SIZES]
    write_ico(os.path.join(OUT, "voxmidi.ico"), images)
    draw(256).save(os.path.join(OUT, "voxmidi.png"), "PNG")
    print(f"wrote {OUT}\\voxmidi.ico ({len(images)} sizes) and voxmidi.png")


if __name__ == "__main__":
    main()
