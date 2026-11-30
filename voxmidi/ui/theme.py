"""VoxMIDI "studio console" look: neutral dark / light surfaces plus four colour presets, applied live.

The tokens are the ones of docs/ui-style.md (v2). There are two independent choices, both switchable
without a restart and both saved in QSettings (`theme`, `accent`):

* the THEME (Dark / Light) picks the neutral surface and text tokens;
* the PRESET (Scarlet / Aqua / Violet / Jade) picks the four role colours: primary (pitch, the sounding
  note, knob values, Start), secondary (triggers and pads), tertiary (chords) and warm (the envelope).
  Dark uses the preset colours as they are. Light uses variants that are darkened until they keep their
  contrast on the recessed surface (which is the darkest thing a role colour is drawn on), so arcs and fills
  have at least 3:1 and text in a role colour at least 4.5:1 - computed here, never eyeballed
  (tests/test_ui_smoke.py checks every preset in both themes).

Two mechanisms keep every widget in step:

* `themed(widget, css)` is `widget.setStyleSheet(css)` for a sheet written with the token PLACEHOLDERS
  (the constants below, e.g. PANEL == "@panel@"). It remembers the original and fills in the current theme's
  and preset's colours; `apply_theme()` re-applies every remembered sheet.
* custom-painted widgets ask `qcolor("panel")` / `qcolor("primary")` ... while they paint, and key any cached
  pixmap on `version()`, so they follow the theme and the preset without being told.
"""

from __future__ import annotations

import colorsys
import logging
import os
import re
import tempfile
import sys
from pathlib import Path

from PyQt6.QtCore import QLocale, QPointF, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPalette, QPolygonF
from PyQt6.QtWidgets import QApplication, QWidget

log = logging.getLogger(__name__)

THEMES = ("Dark", "Light")
DEFAULT_THEME = "Dark"
PRESET_NAMES = ("Scarlet", "Aqua", "Violet", "Jade")
DEFAULT_PRESET = "Scarlet"
PRESET_KEY = "accent"            # the QSettings key of the colour preset
ROLES = ("primary", "secondary", "tertiary", "warm")
_RAW = "_raw_style"

# -------------------------------------------------------------------------------------------- the tokens

SURFACES = {
    "Dark": {"window": "#1b1c1f", "panel": "#2a2b30", "raised": "#34363c", "recess": "#222327",
             "line": "#3d3f46", "text": "#eceef2", "muted": "#9a9ca4", "faint": "#6a6c74"},
    "Light": {"window": "#e6e8ec", "panel": "#f5f6f8", "raised": "#ffffff", "recess": "#e2e4e9",
              "line": "#d2d5dc", "text": "#1c1d21", "muted": "#5d6068", "faint": "#8b8e96"},
}

PRESETS = {
    "Scarlet": {"primary": "#f0525f", "secondary": "#4fd1c1", "tertiary": "#8f93ff", "warm": "#f2d28a"},
    "Aqua": {"primary": "#39cfc3", "secondary": "#f0609e", "tertiary": "#7c9cff", "warm": "#f2d28a"},
    "Violet": {"primary": "#a27cf5", "secondary": "#f2b65c", "tertiary": "#56c2f0", "warm": "#f2d28a"},
    "Jade": {"primary": "#4cc98f", "secondary": "#ef9f5e", "tertiary": "#6fa8f5", "warm": "#f0dc8a"},
}

# status colours (not part of a preset): ok / warn / bad
STATUS = {"Dark": {"ok": "#5ccf8a", "warn": "#f2b65c", "bad": "#ff7a7a"},
          "Light": {"ok": "#1d7a45", "warn": "#9a5b00", "bad": "#c4262e"}}
WARN_BOX = {"Dark": {"warn_bg": "#3a2f1a", "warn_line": "#7d6232"},
            "Light": {"warn_bg": "#fff3dc", "warn_line": "#e6bd6a"}}

LIGHT_TARGET_ARC = 3.0      # arcs, fills, dots on the panel
LIGHT_TARGET_TEXT = 4.5     # text drawn in a role colour


def _rgb(hex_: str) -> tuple[float, float, float]:
    h = hex_.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))     # type: ignore[return-value]


def _hex(rgb) -> str:
    return "#" + "".join(f"{max(0, min(255, int(round(c * 255)))):02x}" for c in rgb)


def luminance(hex_: str) -> float:
    """WCAG relative luminance of a #rrggbb colour."""
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(c) for c in _rgb(hex_))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(a: str, b: str) -> float:
    """WCAG contrast ratio of two #rrggbb colours (1..21)."""
    la, lb = luminance(a), luminance(b)
    if la < lb:
        la, lb = lb, la
    return (la + 0.05) / (lb + 0.05)


def _shift_until(hex_: str, against: str, target: float, darken: bool) -> str:
    """Keep the hue and saturation, move the lightness in 0.5 % steps until `against` contrast >= target."""
    h, l, s = colorsys.rgb_to_hls(*_rgb(hex_))
    out = hex_
    for _ in range(200):
        out = _hex(colorsys.hls_to_rgb(h, l, s))
        if contrast_ratio(out, against) >= target:
            return out
        l = max(0.0, l - 0.005) if darken else min(1.0, l + 0.005)
    return out


def light_variant(hex_: str) -> str:
    """A role colour for the Light theme: darkened until text in it reads on the recessed surface (the worst case)."""
    return _shift_until(hex_, SURFACES["Light"]["recess"], LIGHT_TARGET_TEXT, darken=True)


def role_text_colour(hex_: str, theme: str) -> str:
    """The role colour, or a slightly lighter / darker one when it is below 4.5:1 on the panel (for text)."""
    panel = SURFACES[theme]["panel"]
    if contrast_ratio(hex_, panel) >= LIGHT_TARGET_TEXT:
        return hex_
    return _shift_until(hex_, panel, LIGHT_TARGET_TEXT, darken=(theme == "Light"))


def on_colour(hex_: str) -> str:
    """Text colour on a fill of `hex_`: white or near-black, whichever reads better."""
    return "#ffffff" if contrast_ratio("#ffffff", hex_) >= contrast_ratio("#17181b", hex_) else "#17181b"


def role_colours(preset: str, theme: str) -> dict[str, str]:
    base = PRESETS.get(preset, PRESETS[DEFAULT_PRESET])
    if theme == "Light":
        return {r: light_variant(c) for r, c in base.items()}
    return dict(base)


def _rgba(hex_: str, alpha: int) -> str:
    r, g, b = (int(round(c * 255)) for c in _rgb(hex_))
    return f"rgba({r},{g},{b},{alpha})"


def build_tokens(theme: str, preset: str) -> dict[str, str]:
    """Every token of a (theme, preset) pair as a CSS colour string."""
    t = dict(SURFACES[theme])
    roles = role_colours(preset, theme)
    t.update(roles)
    for r, c in roles.items():
        t[f"{r}_text"] = role_text_colour(c, theme)
        t[f"{r}_weak"] = _rgba(c, 46 if theme == "Dark" else 38)
        t[f"{r}_mid"] = _rgba(c, 110)
    t["on_primary"] = on_colour(roles["primary"])
    t["on_secondary"] = on_colour(roles["secondary"])
    t["on_tertiary"] = on_colour(roles["tertiary"])
    t["on_warm"] = on_colour(roles["warm"])
    t.update(STATUS[theme])
    t["ok_weak"] = _rgba(t["ok"], 40)
    t.update(WARN_BOX[theme])
    t["shadow"] = "rgba(0,0,0,90)" if theme == "Dark" else "rgba(30,34,48,50)"
    t["highlight"] = "rgba(255,255,255,12)" if theme == "Dark" else "rgba(255,255,255,200)"
    return t


# the names the pre-v2 code used, kept as aliases so nothing breaks while it moves over
ALIASES = {"bg": "window", "card": "panel", "sink": "recess", "accent": "primary", "accent_weak": "primary_weak",
           "dim_text": "faint", "seg_out": "recess", "ok_text": "ok"}

# Sheets are written with PLACEHOLDERS ("@panel@"): the constants below. remap() swaps them for the live values.
def _ph(name: str) -> str:
    return f"@{name}@"


WINDOW, PANEL, RAISED, RECESS, LINE = (_ph(k) for k in ("window", "panel", "raised", "recess", "line"))
TEXT, MUTED, FAINT = _ph("text"), _ph("muted"), _ph("faint")
PRIMARY, SECONDARY, TERTIARY, WARM = (_ph(k) for k in ROLES)
PRIMARY_TEXT, PRIMARY_WEAK, ON_PRIMARY = _ph("primary_text"), _ph("primary_weak"), _ph("on_primary")
SECONDARY_TEXT, TERTIARY_TEXT, WARM_TEXT = _ph("secondary_text"), _ph("tertiary_text"), _ph("warm_text")
SECONDARY_WEAK, TERTIARY_WEAK, WARM_WEAK = _ph("secondary_weak"), _ph("tertiary_weak"), _ph("warm_weak")
OK, WARN, BAD, OK_WEAK = _ph("ok"), _ph("warn"), _ph("bad"), _ph("ok_weak")
WARN_BG, WARN_LINE = _ph("warn_bg"), _ph("warn_line")
# old names
BG, CARD, SINK = WINDOW, PANEL, RECESS
ACCENT, ACCENT_WEAK = PRIMARY, PRIMARY_WEAK

FONT_FAMILIES = ["Helvetica Neue", "Helvetica"] if sys.platform == "darwin" else ["Segoe UI Variable Text", "Segoe UI"]
MONO_FAMILIES = ["Menlo", "Monaco"] if sys.platform == "darwin" else ["Cascadia Mono", "Consolas"]
BODY_PX = 14

_current = DEFAULT_THEME
_preset = DEFAULT_PRESET
_tokens: dict[str, str] = build_tokens(DEFAULT_THEME, DEFAULT_PRESET)
_version = 0
_QCOLOR_CACHE: dict[str, QColor] = {}
_TOKEN_CACHE: dict[tuple[str, str], dict[str, str]] = {}
_PH_RE = re.compile(r"@([a-z_]+)@")


def _tokens_for(theme: str, preset: str) -> dict[str, str]:
    key = (theme, preset)
    t = _TOKEN_CACHE.get(key)
    if t is None:
        t = _TOKEN_CACHE[key] = build_tokens(theme, preset)
    return t


def current() -> str:
    """The theme: "Dark" or "Light"."""
    return _current


def preset() -> str:
    """The colour preset: one of PRESET_NAMES."""
    return _preset


def version() -> int:
    """Bumps on every theme or preset change; cached pixmaps key on it."""
    return _version


def tok(name: str, theme: str | None = None, preset_name: str | None = None) -> str:
    """A token value of the current (or the given) theme and preset, as a CSS colour string."""
    name = ALIASES.get(name, name)
    if theme is None and preset_name is None:
        return _tokens[name]
    return _tokens_for(theme or _current, preset_name or _preset)[name]


def qcolor(name: str) -> QColor:
    """A token as a QColor (a copy: callers may change its alpha)."""
    name = ALIASES.get(name, name)
    c = _QCOLOR_CACHE.get(name)
    if c is None:
        c = _QCOLOR_CACHE[name] = _parse(_tokens[name])
    return QColor(c)


def role_color(role: str, text: bool = False) -> QColor:
    """primary / secondary / tertiary / warm, for arcs and fills (text=True: the 4.5:1 variant for text)."""
    return qcolor(f"{role}_text" if text else role)


def _parse(value: str) -> QColor:
    m = re.fullmatch(r"rgba\((\d+),\s*(\d+),\s*(\d+),\s*(\d+)\)", value)
    if m:
        r, g, b, a = (int(x) for x in m.groups())
        return QColor(r, g, b, a)
    return QColor(value)


def remap(css: str, theme: str | None = None) -> str:
    """The stylesheet as it should look now: every "@token@" placeholder replaced by its live value."""
    if not css or "@" not in css:
        return css
    t = _tokens if theme is None or theme == _current else _tokens_for(theme, _preset)
    return _PH_RE.sub(lambda m: t.get(ALIASES.get(m.group(1), m.group(1)), m.group(0)), css)


def themed(widget: QWidget, css: str) -> None:
    """widget.setStyleSheet(css), re-coloured when the theme or the preset changes."""
    if widget.property(_RAW) == css and widget.styleSheet() == remap(css):
        return      # unchanged: re-parsing a sheet re-polishes the widget, which is slow on a busy poll
    widget.setProperty(_RAW, css)
    widget.setStyleSheet(remap(css))


def opaque_on_panel(widget: QWidget) -> None:
    """For custom-painted widgets that repaint often (meters, wheel, pads, piano): the widget fills its own
    background (`fill_panel` in its paintEvent) so Qt does not have to repaint what is behind it each time."""
    widget.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)


opaque_on_card = opaque_on_panel


def fill_panel(painter, event, token: str = "panel") -> None:
    painter.fillRect(event.rect(), qcolor(token))


fill_card = fill_panel


def set_kind(widget: QWidget, kind: str) -> None:
    """Switch a button between the stylesheet variants (primary / danger / ghost / chip / icon)."""
    if widget.property("kind") == kind:
        return
    widget.setProperty("kind", kind)
    st = widget.style()
    st.unpolish(widget)
    st.polish(widget)
    widget.update()


def restyle() -> None:
    """Re-apply every themed sheet for the current theme and preset."""
    app = QApplication.instance()
    if app is None:
        return
    for w in app.allWidgets():
        try:
            raw = w.property(_RAW)
            if raw is not None:
                w.setStyleSheet(remap(str(raw)))
        except Exception:
            log.exception("could not restyle a widget")


# ------------------------------------------------------------------------------------ palette / sheet

def _palette() -> QPalette:
    t = _tokens
    pal = QPalette()
    R, G = QPalette.ColorRole, QPalette.ColorGroup
    pal.setColor(R.Window, _parse(t["window"]))
    pal.setColor(R.WindowText, _parse(t["text"]))
    pal.setColor(R.Base, _parse(t["recess"]))
    pal.setColor(R.AlternateBase, _parse(t["panel"]))
    pal.setColor(R.ToolTipBase, _parse(t["raised"]))
    pal.setColor(R.ToolTipText, _parse(t["text"]))
    pal.setColor(R.Text, _parse(t["text"]))
    pal.setColor(R.Button, _parse(t["raised"]))
    pal.setColor(R.ButtonText, _parse(t["text"]))
    pal.setColor(R.BrightText, QColor("#ffffff"))
    pal.setColor(R.Highlight, _parse(t["primary"]))
    pal.setColor(R.HighlightedText, _parse(t["on_primary"]))
    pal.setColor(R.PlaceholderText, _parse(t["faint"]))
    pal.setColor(R.Link, _parse(t["primary_text"]))
    for role in (R.WindowText, R.Text, R.ButtonText):
        pal.setColor(G.Disabled, role, _parse(t["faint"]))
    return pal


def _icon_dir() -> Path:
    """Where the small arrow PNGs the stylesheet needs are written (VOXMIDI_ICON_DIR overrides; the tests use it)."""
    d = Path(os.environ.get("VOXMIDI_ICON_DIR") or Path(tempfile.gettempdir()) / "voxmidi_ui_icons")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _arrow(direction: str, color: str) -> str:
    """Path of a small triangle PNG (QSS can only take arrows from files). '' when it cannot be written."""
    try:
        path = _icon_dir() / f"arrow_{direction}_{color.lstrip('#')}.png"
        if not path.exists():
            img = QImage(18, 12, QImage.Format.Format_ARGB32)
            img.fill(0)
            p = QPainter(img)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(color))
            if direction == "down":
                poly = QPolygonF([QPointF(3, 3), QPointF(15, 3), QPointF(9, 9.5)])
            else:
                poly = QPolygonF([QPointF(3, 9), QPointF(15, 9), QPointF(9, 2.5)])
            p.drawPolygon(poly)
            p.end()
            img.save(str(path))
        return path.as_posix()
    except Exception:
        log.warning("could not write the arrow icons", exc_info=True)
        return ""


def _lighter(color: str, pct: int) -> str:
    return _parse(color).lighter(pct).name()


def _base_sheet() -> str:
    t = _tokens
    dark = _current == "Dark"
    up, down = _arrow("up", t["muted"]), _arrow("down", t["muted"])
    arrows = ""
    if up and down:
        arrows = (f"QComboBox::down-arrow {{ image:url({down}); width:9px; height:6px; }}"
                  f"QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image:url({up}); width:9px; height:6px; }}"
                  f"QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image:url({down}); width:9px; height:6px; }}")
    hov_primary = _lighter(t["primary"], 110) if dark else _parse(t["primary"]).darker(110).name()
    hov_raised = _lighter(t["raised"], 112) if dark else _parse(t["raised"]).darker(104).name()
    hov_recess = _lighter(t["recess"], 118) if dark else _parse(t["recess"]).darker(104).name()
    return f"""
QToolTip {{ background:{t['raised']}; color:{t['text']}; border:1px solid {t['line']}; padding:5px 8px; }}
QStatusBar {{ background:{t['window']}; color:{t['muted']}; }}
QStatusBar::item {{ border:0; }}

QGroupBox {{ background:transparent; border:1px solid {t['line']}; border-radius:12px; margin:0;
            padding:32px 14px 14px 14px; }}
QGroupBox::title {{ subcontrol-origin:padding; subcontrol-position:top left; left:16px; top:10px;
                   color:{t['muted']}; font-size:13px; font-weight:600; }}

QPushButton {{ background:{t['raised']}; color:{t['text']}; border:1px solid {t['line']}; border-radius:8px;
              padding:4px 14px; min-height:20px; font-weight:600; }}
QPushButton:hover {{ background:{hov_raised}; }}
QPushButton:pressed {{ background:{t['recess']}; }}
QPushButton:disabled {{ color:{t['faint']}; background:{t['recess']}; border-color:transparent; }}
QPushButton:default, QPushButton[kind="primary"] {{ background:{t['primary']}; color:{t['on_primary']};
                                                   border:1px solid {t['primary']}; }}
QPushButton:default:hover, QPushButton[kind="primary"]:hover {{ background:{hov_primary}; }}
QPushButton:default:disabled, QPushButton[kind="primary"]:disabled {{ background:{t['primary_weak']};
                                                                     color:{t['faint']}; border-color:transparent; }}
QPushButton[kind="danger"] {{ background:transparent; color:{t['primary_text']}; border:1px solid {t['primary']}; }}
QPushButton[kind="danger"]:hover {{ background:{t['primary_weak']}; }}
QPushButton[kind="ghost"] {{ background:transparent; color:{t['text']}; font-weight:500; border-color:transparent; }}
QPushButton[kind="ghost"]:hover {{ background:{t['recess']}; }}
QPushButton[kind="ghost"]:disabled {{ color:{t['faint']}; background:transparent; }}
QPushButton[kind="chip"] {{ background:{t['raised']}; border:1px solid {t['line']}; border-radius:8px; padding:2px 10px;
                           min-height:18px; font-size:12px; }}
QPushButton[kind="plus"] {{ background:{t['secondary_weak']}; color:{t['secondary_text']}; padding:0; min-width:26px;
                           max-width:26px; min-height:26px; max-height:26px; border-radius:13px; font-size:17px;
                           border:0; }}
QPushButton[kind="plus"]:hover {{ background:{t['secondary_mid']}; }}
QPushButton[kind="plus"]:disabled {{ background:{t['recess']}; color:{t['faint']}; }}
QToolButton {{ background:transparent; color:{t['muted']}; border:0; border-radius:8px; padding:5px 10px;
              font-weight:600; }}
QToolButton:hover, QToolButton:pressed {{ background:{t['recess']}; color:{t['text']}; }}
QToolButton[kind="pill"] {{ background:{t['recess']}; color:{t['text']}; }}
QToolButton[kind="pill"]:hover {{ background:{hov_recess}; }}
QToolButton::menu-indicator {{ image:none; width:0px; }}
QToolButton[kind="icon"] {{ min-width:30px; max-width:30px; min-height:30px; max-height:30px; padding:0;
                           border-radius:15px; font-size:16px; }}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background:{t['recess']}; color:{t['text']};
    border:1px solid transparent; border-radius:8px; padding:4px 8px; min-height:20px;
    selection-background-color:{t['primary']}; selection-color:{t['on_primary']}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border:1px solid {t['primary']}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ color:{t['faint']}; }}
QLineEdit#knobEditor {{ background:{t['raised']}; border:1px solid {t['primary']}; font-weight:600; }}
QLineEdit#knobEditor[invalid="true"] {{ border:1px solid {t['bad']}; }}
QComboBox {{ padding-right:8px; }}
QComboBox::drop-down {{ subcontrol-origin:padding; subcontrol-position:center right; width:24px; border:0; }}
QComboBox QAbstractItemView {{ background:{t['raised']}; color:{t['text']}; border:1px solid {t['line']};
    padding:4px; outline:0; selection-background-color:{t['primary_weak']}; selection-color:{t['text']}; }}
QComboBox QAbstractItemView::item {{ min-height:24px; padding:2px 8px; }}
QComboBox QLineEdit, QAbstractSpinBox QLineEdit {{ background:transparent; border:0; padding:0; }}
QSpinBox, QDoubleSpinBox {{ padding-right:8px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-origin:border; subcontrol-position:top right;
    width:22px; border:0; background:transparent; margin:2px 2px 0 0; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin:border; subcontrol-position:bottom right;
    width:22px; border:0; background:transparent; margin:0 2px 2px 0; }}
{arrows}

QMenu {{ background:{t['raised']}; color:{t['text']}; border:1px solid {t['line']}; padding:5px; border-radius:8px; }}
QMenu::item {{ padding:6px 24px 6px 12px; border-radius:6px; }}
QMenu::item:selected {{ background:{t['recess']}; color:{t['text']}; }}
QMenu::item:disabled {{ color:{t['faint']}; }}
QMenu::separator {{ height:1px; background:{t['line']}; margin:5px 8px; }}

QScrollArea {{ background:transparent; border:0; }}
QScrollBar:vertical {{ background:transparent; width:12px; margin:2px; }}
QScrollBar::handle:vertical {{ background:{t['line']}; border-radius:4px; min-height:28px; margin:0 2px; }}
QScrollBar::handle:vertical:hover {{ background:{t['faint']}; }}
QScrollBar:horizontal {{ background:transparent; height:12px; margin:2px; }}
QScrollBar::handle:horizontal {{ background:{t['line']}; border-radius:4px; min-width:28px; margin:2px 0; }}
QScrollBar::handle:horizontal:hover {{ background:{t['faint']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width:0; height:0; background:none; border:0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background:none; }}

QProgressBar {{ background:{t['recess']}; border:0; border-radius:5px; min-height:10px; max-height:10px; }}
QProgressBar::chunk {{ background:{t['primary']}; border-radius:5px; }}

QTreeView {{ background:transparent; alternate-background-color:{t['recess']}; color:{t['text']};
            border:1px solid {t['line']}; border-radius:10px; outline:0; }}
QTreeView::item {{ padding:3px 4px; }}
QTreeView::item:selected {{ background:{t['primary_weak']}; color:{t['text']}; }}
QHeaderView::section {{ background:transparent; color:{t['muted']}; border:0; border-bottom:1px solid {t['line']};
                       padding:5px 8px; font-weight:600; }}
QFrame[frameShape="4"] {{ background:{t['line']}; border:0; max-height:1px; }}
QDialog, QWizard, QWizardPage {{ background:{t['panel']}; }}
"""


def ensure_fusion(app: QApplication) -> None:
    """Fusion style, set once and before any window exists. Swapping the style object later (every
    theme change would) crashes Qt once a QWizard has been polished by a stylesheet and destroyed."""
    if not app.property("voxmidi_fusion"):
        app.setStyle("Fusion")
        app.setProperty("voxmidi_fusion", True)


def body_font() -> QFont:
    f = QFont()
    f.setFamilies(FONT_FAMILIES)
    f.setPixelSize(BODY_PX)
    f.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return f


def mono_font(px: int = 12) -> QFont:
    f = QFont()
    f.setFamilies(MONO_FAMILIES)
    f.setStyleHint(QFont.StyleHint.Monospace)
    f.setPixelSize(px)
    return f


def label_font(px: int = 12, weight: int = 600) -> QFont:
    """The 12 px / 600 label font of knobs and small captions."""
    f = QFont()
    f.setFamilies(FONT_FAMILIES)
    f.setPixelSize(px)
    f.setWeight(QFont.Weight(weight))
    return f


def apply_theme(app: QApplication, name: str = DEFAULT_THEME, preset_name: str | None = None) -> str:
    """Fusion style + the dark or light tokens (+ a colour preset). Returns the theme actually applied."""
    global _current, _preset, _tokens, _version
    name = name if name in THEMES else DEFAULT_THEME
    if preset_name is None:
        preset_name = _preset
    elif preset_name not in PRESETS:
        preset_name = DEFAULT_PRESET
    ensure_fusion(app)
    # Numbers everywhere in ASCII digits regardless of the Windows locale
    # (a Thai locale otherwise renders spinbox values as Thai numerals).
    QLocale.setDefault(QLocale.c())
    _current, _preset = name, preset_name
    _tokens = _tokens_for(_current, _preset)
    _QCOLOR_CACHE.clear()
    _version += 1
    if not app.property("voxmidi_font"):
        app.setFont(body_font())
        app.setProperty("voxmidi_font", True)
    app.setPalette(_palette())
    app.setStyleSheet(_base_sheet())
    restyle()
    return name


def apply_preset(app: QApplication, preset_name: str) -> str:
    """Switch the colour preset live (the theme stays). Unknown names fall back to the default preset."""
    apply_theme(app, _current, preset_name if preset_name in PRESETS else DEFAULT_PRESET)
    return _preset
