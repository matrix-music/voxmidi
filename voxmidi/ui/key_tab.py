"""The Key tab: key restriction (root + scale list + custom notes) and auto key detection.

Pure view. `KeyTab` knows nothing about the engine; it emits signals for what the user
did and the window feeds it the state back through `show_key` and `set_detection`.
"""

from __future__ import annotations

import logging

import numpy as np
from PyQt6.QtCore import QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (QComboBox, QFrame, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                             QSizePolicy, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ..dsp.notes import NOTE_NAMES
from ..dsp.scales import CUSTOM, SCALE_NAMES, SCALES
from . import theme
from .guard import guarded
from .theme import LINE, MUTED, ON_PRIMARY, PRIMARY, RECESS, TEXT, fill_panel, opaque_on_panel, qcolor, themed
from .widgets import ToggleSwitch

log = logging.getLogger(__name__)

MAX_SUGGESTIONS = 5
CONF_MEDIUM, CONF_HIGH = 0.15, 0.30   # confidence < 0.15 low, < 0.30 medium, otherwise high
BLACK_PCS = (1, 3, 6, 8, 10)
AUTO_EXPLAIN = ("Sing a few phrases. Auto key locks after ~4 s and only changes if another key fits clearly "
                "better for 3 s. If your melody changes key, pick one here.")

DIM = MUTED


def notes_text(root: int, scale: str, custom=None) -> str:
    """'D E F G A B C' - the notes of a scale for a root (custom: C..B order, root ignored)."""
    if scale == CUSTOM:
        if custom is None:
            return ""
        return " ".join(NOTE_NAMES[pc] for pc in range(12) if custom[pc])
    return " ".join(NOTE_NAMES[(root + step) % 12] for step in SCALES[scale])


def confidence_label(conf: float) -> str:
    return "low" if conf < CONF_MEDIUM else ("medium" if conf < CONF_HIGH else "high")


class PitchHistogram(QWidget):
    """12 bars C..B: the share of sung time per pitch class. Bars of the applied key's notes are lit."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hist = (0.0,) * 12
        self._mask = np.ones(12, dtype=bool)
        opaque_on_panel(self)
        self.setMinimumHeight(120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setToolTip("How much of your singing landed on each note. Bright bars and letters are notes of "
                        "the key that is applied now.")

    def sizeHint(self):
        return QSize(380, 150)

    def set_data(self, hist, mask) -> None:
        h = tuple(float(v) for v in tuple(hist)[:12])
        h = h + (0.0,) * (12 - len(h))
        m = np.asarray(mask, dtype=bool)
        if m.shape != (12,):
            m = np.ones(12, dtype=bool)
        if h == self._hist and np.array_equal(m, self._mask):
            return
        self._hist, self._mask = h, m.copy()
        self.setToolTip("How much of your singing landed on each note. Bright bars and letters are notes of the "
                        "key that is applied now.\n" +
                        "  ".join(f"{NOTE_NAMES[i]} {round(v * 100)}%" for i, v in enumerate(h) if v >= 0.005))
        self.update()

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            fill_panel(p, event)
            w, h = float(self.width()), float(self.height())
            bar_in, bar_out = qcolor("primary"), qcolor("line")
            lbl_in, lbl_out = qcolor("text"), qcolor("muted")
            label_h = 20.0
            top, left, right = 16.0, 8.0, 8.0
            plot_h = h - label_h - top - 2.0
            if plot_h < 10 or w < 60:
                return
            slot = (w - left - right) / 12.0
            bar_w = slot * 0.64
            vmax = max(max(self._hist), 0.2)   # a nearly empty histogram does not blow one bar up to full height
            base = top + plot_h
            p.setPen(QPen(qcolor("line"), 1.0))
            p.drawLine(int(left), int(base), int(w - right), int(base))

            font = QFont(self.font())
            font.setPixelSize(12)
            for pc in range(12):
                x = left + slot * pc + (slot - bar_w) / 2.0
                v = self._hist[pc]
                in_key = bool(self._mask[pc])
                bh = plot_h * min(1.0, v / vmax)
                if bh > 0.5:
                    col = QColor(bar_in if in_key else bar_out)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(col)
                    p.drawRoundedRect(QRectF(x, base - bh, bar_w, bh), 3, 3)
                else:
                    p.setPen(QPen(bar_in if in_key else bar_out, 2.0))   # a stub so every note shows
                    p.drawLine(int(x), int(base) - 1, int(x + bar_w), int(base) - 1)
                f = QFont(font)
                f.setBold(in_key)
                p.setFont(f)
                if v >= 0.05 and bh > 0.5:
                    p.setPen(lbl_in if in_key else lbl_out)
                    p.drawText(QRectF(x - 6, base - bh - 15, bar_w + 12, 14), Qt.AlignmentFlag.AlignCenter,
                               f"{round(v * 100)}")
                p.setPen(lbl_in if in_key else lbl_out)
                p.drawText(QRectF(x - 6, base + 3, bar_w + 12, label_h - 3), Qt.AlignmentFlag.AlignCenter,
                           NOTE_NAMES[pc])
                if in_key:   # a small marker under the letter of every note of the applied key
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(bar_in)
                    p.drawEllipse(QRectF(x + bar_w / 2.0 - 1.5, h - 4.0, 3.0, 3.0))
            if max(self._hist) <= 0.0:
                p.setPen(qcolor("muted"))
                p.setFont(font)
                p.drawText(QRectF(0, top, w, plot_h), Qt.AlignmentFlag.AlignCenter, "Sing to fill this in")
        finally:
            p.end()


NOTES_PROMPT = "Sing your melody once, then press Done."


def pcs_text(pcs) -> str:
    """(0, 2, 4, 7) -> 'C D E G'."""
    return " ".join(NOTE_NAMES[int(p) % 12] for p in sorted(set(int(p) for p in pcs)))


class NotesModePanel(QWidget):
    """Notes mode: sing a melody once and lock the key to exactly the notes in it.

    A pure view. `set_collecting()` is fed from the engine state while it listens;
    `show_locked()` / `show_message()` report the outcome. The window owns the logic.
    """

    startRequested = pyqtSignal()
    doneRequested = pyqtSignal()
    cancelRequested = pyqtSignal()

    def __init__(self, parent=None, compact: bool = False):
        super().__init__(parent)
        self.compact = bool(compact)
        self.collecting = False
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.start_btn = QPushButton("Notes mode")
        self.start_btn.setProperty("kind", "primary")
        self.start_btn.setToolTip("Sing your melody once. VoxMIDI then locks to exactly the notes you sang\n"
                                  "(a Custom scale; Auto key switches off). Needs the audio running.")
        self.start_btn.clicked.connect(lambda _=False: self.startRequested.emit())
        row.addWidget(self.start_btn)
        row.addStretch(1)
        self.done_btn = QPushButton("Done")
        self.done_btn.setToolTip("Stop listening and lock to the notes heard.")
        self.done_btn.clicked.connect(lambda _=False: self.doneRequested.emit())
        row.addWidget(self.done_btn)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setToolTip("Stop listening and keep the key as it was.")
        self.cancel_btn.clicked.connect(lambda _=False: self.cancelRequested.emit())
        row.addWidget(self.cancel_btn)
        v.addLayout(row)

        self.prompt_label = QLabel(NOTES_PROMPT)
        self.prompt_label.setWordWrap(True)
        v.addWidget(self.prompt_label)
        self.heard_label = QLabel("")
        self.heard_label.setWordWrap(True)
        themed(self.heard_label, f"font-weight:bold; color:{TEXT};")
        v.addWidget(self.heard_label)
        self.result_label = QLabel("")
        self.result_label.setWordWrap(True)
        themed(self.result_label, f"color:{DIM};")
        v.addWidget(self.result_label)
        self._sync()

    def _sync(self) -> None:
        c = self.collecting
        self.start_btn.setVisible(not c)
        self.done_btn.setVisible(c)
        self.cancel_btn.setVisible(c)
        self.prompt_label.setVisible(c)
        self.heard_label.setVisible(c)
        self.result_label.setVisible(not c and bool(self.result_label.text()))

    def set_collecting(self, on: bool, pcs=(), seconds: float = 0.0) -> None:
        self.collecting = bool(on)
        if on:
            heard = pcs_text(pcs)
            self.heard_label.setText(f"Heard: {heard}   ({float(seconds):.1f} s)" if heard
                                     else f"Heard: nothing yet - sing   ({float(seconds):.1f} s)")
            self.result_label.setText("")
        self._sync()

    def show_locked(self, pcs) -> None:
        self.collecting = False
        self.result_label.setText(f"Locked to {pcs_text(pcs)}")
        themed(self.result_label, "color:@ok@; font-weight:bold;")
        self._sync()

    def show_message(self, text: str) -> None:
        self.collecting = False
        self.result_label.setText(text)
        themed(self.result_label, f"color:{DIM};")
        self._sync()


class SuggestionRow(QWidget):
    applyClicked = pyqtSignal(int)   # row index

    def __init__(self, index: int, parent=None):
        super().__init__(parent)
        self.index = index
        self.root = 0
        self.scale = "Major"
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.name_label = QLabel("")
        themed(self.name_label, f"font-weight:bold; color:{TEXT};")
        self.name_label.setMinimumWidth(120)
        lay.addWidget(self.name_label)
        self.notes_label = QLabel("")
        themed(self.notes_label, f"color:{DIM};")
        lay.addWidget(self.notes_label, 1)
        self.fit_label = QLabel("")
        self.fit_label.setMinimumWidth(40)
        self.fit_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.fit_label.setToolTip("How well your singing fits this key.")
        lay.addWidget(self.fit_label)
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setProperty("kind", "primary")
        self.apply_btn.setToolTip("Use this key. This turns Auto key off - you stay in charge.")
        self.apply_btn.clicked.connect(lambda _=False: self.applyClicked.emit(self.index))
        lay.addWidget(self.apply_btn)

    def set_suggestion(self, root: int, scale: str, fit: int) -> None:
        self.root, self.scale = int(root) % 12, scale
        self.name_label.setText(f"{NOTE_NAMES[self.root]} {scale}")
        self.notes_label.setText(notes_text(self.root, scale))
        self.fit_label.setText(f"{fit}%")


class KeyTab(QWidget):
    keyPicked = pyqtSignal(int, str)        # (root, scale) chosen from the combo / list; scale may be "Custom"
    customChanged = pyqtSignal(object)      # tuple of 12 bools (C..B) after a toggle
    autoToggled = pyqtSignal(bool)
    listenAgain = pyqtSignal()
    suggestionApplied = pyqtSignal(int, str)
    notesStart = pyqtSignal()
    notesDone = pyqtSignal()
    notesCancel = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._applied_scale = "Chromatic"
        self._custom: tuple = (True,) * 12      # the notes shown on the toggles (applied key's notes)
        self._custom_mode = False
        self._sugg_sig: tuple = ()
        self._rows_data: list = []
        self._sure = None

        outer = QHBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 14)
        outer.setSpacing(18)
        left = QVBoxLayout()
        left.setSpacing(14)
        left.addWidget(self._build_restriction(), 1)
        left.addWidget(self._build_notes_mode())
        outer.addLayout(left, 5)
        outer.addWidget(self._build_auto(), 6)

    # -- construction ---------------------------------------------------------

    def _build_restriction(self) -> QGroupBox:
        box = QGroupBox("Key restriction")
        v = QVBoxLayout(box)
        v.setSpacing(6)

        self.now_label = QLabel("Chromatic")
        themed(self.now_label, f"font-size:18px; font-weight:700; color:{TEXT};")
        v.addWidget(self.now_label)

        row = QHBoxLayout()
        row.addWidget(QLabel("Root"))
        self.root_combo = QComboBox()
        self.root_combo.addItems(NOTE_NAMES)
        self.root_combo.setToolTip("Root note of the key. The list below shows the notes of each scale for this root.")
        self.root_combo.currentIndexChanged.connect(self._on_root_changed)
        row.addWidget(self.root_combo)
        row.addStretch(1)
        v.addLayout(row)

        self.scale_list = QTreeWidget()
        self.scale_list.setColumnCount(2)
        self.scale_list.setHeaderLabels(["Scale", "Notes"])
        self.scale_list.setRootIsDecorated(False)
        self.scale_list.setUniformRowHeights(True)
        self.scale_list.setIndentation(0)
        self.scale_list.setAlternatingRowColors(True)
        self.scale_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scale_list.setMinimumHeight(150)
        self.scale_list.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.scale_list.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.scale_list.header().setStretchLastSection(True)
        self.scale_list.setToolTip("Pick a scale. Only its notes are played; the others are snapped to the "
                                   "nearest one. Picking a key here turns Auto key off.")
        self.scale_items: dict[str, QTreeWidgetItem] = {}
        for name in SCALE_NAMES:
            it = QTreeWidgetItem([name, ""])
            it.setData(0, Qt.ItemDataRole.UserRole, name)
            self.scale_list.addTopLevelItem(it)
            self.scale_items[name] = it
        self.scale_list.currentItemChanged.connect(self._on_scale_changed)
        v.addWidget(self.scale_list, 1)

        self.custom_caption = QLabel("")
        self.custom_caption.setWordWrap(True)
        themed(self.custom_caption, f"color:{DIM};")
        v.addWidget(self.custom_caption)
        row = QHBoxLayout()
        row.setSpacing(3)
        self.custom_buttons: list[QPushButton] = []
        for pc in range(12):
            b = QPushButton(NOTE_NAMES[pc])
            b.setCheckable(True)
            b.setMinimumWidth(26)
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            b.setFixedHeight(34)
            b.setProperty("black", pc in BLACK_PCS)
            themed(b,
                   f"QPushButton {{ padding:0px; min-height:34px; border-radius:8px; background:{RECESS}; color:{MUTED};"
                   f" border:1px solid transparent; }}"
                   f"QPushButton[black=\"true\"] {{ background:{LINE}; color:{TEXT}; }}"
                   f"QPushButton:hover {{ border-color:{LINE}; }}"
                   f"QPushButton:checked {{ background:{PRIMARY}; color:{ON_PRIMARY}; font-weight:bold; }}"
                   f"QPushButton:disabled:checked {{ background:@primary_mid@; color:{ON_PRIMARY}; }}"
                   f"QPushButton:disabled:!checked {{ background:{RECESS}; color:{LINE}; }}")
            b.toggled.connect(lambda on, pc=pc: self._on_custom_toggled(pc, on))
            self.custom_buttons.append(b)
            row.addWidget(b)
        v.addLayout(row)
        self._refresh_scale_texts()
        self._sync_custom_enabled()
        return box

    def _build_notes_mode(self) -> QGroupBox:
        box = QGroupBox("Notes mode")
        v = QVBoxLayout(box)
        self.notes_panel = NotesModePanel()
        self.notes_panel.startRequested.connect(self.notesStart)
        self.notes_panel.doneRequested.connect(self.notesDone)
        self.notes_panel.cancelRequested.connect(self.notesCancel)
        intro = QLabel("Sing a melody once and VoxMIDI locks to exactly the notes in it - handy for a tune "
                       "that does not fit a standard scale.")
        intro.setWordWrap(True)
        themed(intro, f"color:{DIM};")
        v.addWidget(intro)
        v.addWidget(self.notes_panel)
        return box

    def _build_auto(self) -> QGroupBox:
        box = QGroupBox("Auto key detect")
        v = QVBoxLayout(box)
        v.setSpacing(6)

        row = QHBoxLayout()
        self.auto_check = ToggleSwitch("Auto key")
        self.auto_check.setChecked(True)
        self.auto_check.setToolTip("Let VoxMIDI pick and follow the key while you sing (same switch as on the "
                                   "Play tab). Choosing a key yourself turns it off.")
        self.auto_check.toggled.connect(self.autoToggled)
        row.addWidget(self.auto_check)
        row.addStretch(1)
        self.listen_btn = QPushButton("Listen again")
        self.listen_btn.setToolTip("Forget what you sang so far and start the histogram over (new song).\n"
                                   "Does not change the key that is applied now or the Auto key switch.")
        self.listen_btn.clicked.connect(lambda _=False: self.listenAgain.emit())
        row.addWidget(self.listen_btn)
        v.addLayout(row)

        self.explain_label = QLabel(AUTO_EXPLAIN)
        self.explain_label.setWordWrap(True)
        themed(self.explain_label, f"color:{DIM};")
        v.addWidget(self.explain_label)

        self.histogram = PitchHistogram()
        v.addWidget(self.histogram, 1)
        self.heard_label = QLabel("Heard 0.0 s of singing")
        themed(self.heard_label, f"color:{DIM};")
        v.addWidget(self.heard_label)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        v.addWidget(line)

        head = QHBoxLayout()
        cap = QLabel("Best-fitting keys")
        themed(cap, "font-weight:bold;")
        head.addWidget(cap)
        head.addStretch(1)
        self.sure_label = QLabel("")
        head.addWidget(self.sure_label)
        v.addLayout(head)

        self.empty_label = QLabel("Nothing to suggest yet - sing a few phrases.")
        themed(self.empty_label, f"color:{DIM};")
        v.addWidget(self.empty_label)
        self.rows: list[SuggestionRow] = []
        for i in range(MAX_SUGGESTIONS):
            r = SuggestionRow(i)
            r.applyClicked.connect(self._on_row_apply)
            r.hide()
            self.rows.append(r)
            v.addWidget(r)
        return box

    # -- helpers --------------------------------------------------------------

    def _selected_scale(self) -> str:
        it = self.scale_list.currentItem()
        return str(it.data(0, Qt.ItemDataRole.UserRole)) if it is not None else "Chromatic"

    def _refresh_scale_texts(self) -> None:
        sig = (self.root_combo.currentIndex(), self._custom)
        if sig == getattr(self, "_scale_texts_sig", None):
            return                       # the poll calls this every tick; the texts only change with root / custom
        self._scale_texts_sig = sig
        root = self.root_combo.currentIndex()
        rn = NOTE_NAMES[root]
        for name, it in self.scale_items.items():
            if name == CUSTOM:
                txt = notes_text(0, CUSTOM, self._custom) or "-"
                it.setText(1, txt)
                it.setToolTip(0, "Custom: toggle any of the 12 notes below.")
                it.setToolTip(1, f"Custom: {txt}")
            else:
                txt = notes_text(root, name)
                it.setText(1, txt)
                tip = f"{rn} {name}: {txt}"
                it.setToolTip(0, tip)
                it.setToolTip(1, tip)

    def _sync_custom_enabled(self) -> None:
        on = self._custom_mode
        for b in self.custom_buttons:
            b.setEnabled(on)
        self.root_combo.setToolTip("Root note of the key. The list shows the notes of each scale for this root."
                                   + ("\nIgnored while Custom is selected (Custom uses the notes you toggle)." if on
                                      else ""))
        self.custom_caption.setText("Custom notes - click a note to switch it on or off (one must stay on)."
                                    if on else "Notes of the applied key. Select Custom in the list to edit them.")

    def _set_buttons(self, custom) -> None:
        self._custom = tuple(bool(c) for c in custom)
        for b, c in zip(self.custom_buttons, self._custom):
            if b.isChecked() != c:
                b.blockSignals(True)
                b.setChecked(c)
                b.blockSignals(False)
        self._refresh_scale_texts()

    # -- slots ----------------------------------------------------------------

    @guarded
    def _on_root_changed(self, *_) -> None:
        self._refresh_scale_texts()
        if self._selected_scale() != CUSTOM:
            self.keyPicked.emit(self.root_combo.currentIndex(), self._selected_scale())

    @guarded
    def _on_scale_changed(self, cur, prev) -> None:
        if cur is None:
            return
        scale = str(cur.data(0, Qt.ItemDataRole.UserRole))
        self.keyPicked.emit(self.root_combo.currentIndex(), scale)

    @guarded
    def _on_custom_toggled(self, pc: int, on: bool) -> None:
        new = tuple(b.isChecked() for b in self.custom_buttons)
        if not any(new):
            # the last note stays on: put the button back, tell nobody
            b = self.custom_buttons[pc]
            b.blockSignals(True)
            b.setChecked(True)
            b.blockSignals(False)
            return
        self._custom = new
        self._refresh_scale_texts()
        self.customChanged.emit(new)

    @guarded
    def _on_row_apply(self, i: int) -> None:
        if 0 <= i < len(self.rows) and not self.rows[i].isHidden():
            r = self.rows[i]
            self.suggestionApplied.emit(r.root, r.scale)

    # -- state in -------------------------------------------------------------

    def show_key(self, root: int, scale: str, mask, custom, auto: bool, text: str) -> None:
        """Mirror the applied key (signals blocked: following the engine never calls the engine)."""
        self._applied_scale = scale
        it = self.scale_items.get(scale)
        if it is not None and self.scale_list.currentItem() is not it:
            self.scale_list.blockSignals(True)
            self.scale_list.setCurrentItem(it)
            self.scale_list.blockSignals(False)
        if scale != CUSTOM and self.root_combo.currentIndex() != int(root) % 12:
            self.root_combo.blockSignals(True)
            self.root_combo.setCurrentIndex(int(root) % 12)
            self.root_combo.blockSignals(False)
        self._custom_mode = scale == CUSTOM
        self._set_buttons(custom if custom is not None else mask)
        self._sync_custom_enabled()
        self.auto_check.blockSignals(True)
        self.auto_check.setChecked(bool(auto))
        self.auto_check.blockSignals(False)
        self.now_label.setText(text)
        self._mask = np.asarray(mask, dtype=bool)
        self.histogram.set_data(self.histogram._hist, self._mask)

    def _render_sure(self) -> None:
        """"how sure: high" in the colour of its level (the colour is looked up now, so a theme change can redo it)."""
        if self._sure is None:
            return
        lab, conf = self._sure
        col = {"low": theme.tok("warn"), "medium": theme.tok("muted"), "high": theme.tok("ok")}[lab]
        self.sure_label.setText(f"how sure: <span style='color:{col}; font-weight:bold'>{lab}</span>")
        self.sure_label.setTextFormat(Qt.TextFormat.RichText)
        self.sure_label.setToolTip(f"Confidence {conf:.2f}. low < {CONF_MEDIUM:.2f} <= medium < "
                                   f"{CONF_HIGH:.2f} <= high. It says how clearly your notes pick one key.")

    def refresh_theme(self) -> None:
        """After a theme or colour-preset change: redo the text that carries its own colour."""
        self._render_sure()

    def set_detection(self, hist, voiced_s: float, suggestions) -> None:
        self.histogram.set_data(hist, self.histogram._mask)
        self.heard_label.setText(f"Heard {float(voiced_s):.1f} s of singing")
        sugg = tuple(suggestions or ())[:MAX_SUGGESTIONS]
        sig = tuple((s.root, s.scale, int(round(s.score * 100)), round(float(s.confidence), 3)) for s in sugg)
        if sig == self._sugg_sig:
            return
        self._sugg_sig = sig
        self.empty_label.setVisible(not sig)
        if sig:
            conf = sig[0][3]
            lab = confidence_label(conf)
            self._sure = (lab, conf)
            self._render_sure()
        else:
            self._sure = None
            self.sure_label.setText("")
            self.sure_label.setToolTip("")
        for i, r in enumerate(self.rows):
            if i < len(sig):
                r.set_suggestion(sig[i][0], sig[i][1], sig[i][2])
                r.show()
            else:
                r.hide()
