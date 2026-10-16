"""The Chords tab: which chord each sung note plays, voicing, and the "suggest" helper.

Pure view. `ChordsTab` knows nothing about the engine; it emits signals for what the user did
and the window feeds the engine state back through `set_controls`, `set_voicing`, `set_table`
and `set_live`.
"""

from __future__ import annotations

import logging

from PyQt6.QtCore import QLocale, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QFont, QPainter
from PyQt6.QtWidgets import (QComboBox, QFrame, QGroupBox, QHBoxLayout, QLabel, QPushButton, QSpinBox,
                             QVBoxLayout, QWidget)

from ..chords.mapping import PRESETS, suggestions_for_note
from ..chords.theory import parse_chord
from ..dsp.notes import NOTE_NAMES, note_name
from .guard import guarded
from .theme import LINE, MUTED, PRIMARY, RECESS, TEXT, TERTIARY_TEXT, WARN, qcolor, themed
from .widgets import SegmentedSwitch, ToggleSwitch

log = logging.getLogger(__name__)

NO_CHORD = "No chord"
SUGGEST_COUNT = 10
INVERSIONS = (("Root", 0), ("1st", 1), ("2nd", 2), ("3rd", 3))
SPREADS = (("Close", "close"), ("Open", "open"), ("Wide", "wide"))
SUGGEST_HINT = "Sing a few phrases first (auto key listens to what you sing)."
DIM = MUTED
EDIT_BAD = f"QLineEdit {{ border:1px solid {PRIMARY}; }}"


def chord_notes_text(notes) -> str:
    return " ".join(note_name(int(n)) for n in notes)


def _spin(lo: int, hi: int, value: int, width: int = 0) -> QSpinBox:
    sp = QSpinBox()
    sp.setLocale(QLocale.c())     # a Thai OS locale would draw Thai numerals
    sp.setRange(lo, hi)
    sp.setValue(value)
    if width:
        sp.setFixedWidth(width)
    return sp


def _quiet(widget, setter, value) -> None:
    widget.blockSignals(True)
    try:
        setter(value)
    finally:
        widget.blockSignals(False)


class ChordRow(QFrame):
    """One key note: its name, the chord it plays now, a chord picker and a Reset button."""

    chosen = pyqtSignal(int, str)    # pc, chord text (already checked with parse_chord) or NO_CHORD
    reset = pyqtSignal(int)

    def __init__(self, pc: int, suggestions: list[str], parent=None):
        super().__init__(parent)
        self.pc = int(pc)
        self.setObjectName("chordRow")
        self._lit = False
        h = QHBoxLayout(self)
        h.setContentsMargins(8, 3, 8, 3)
        h.setSpacing(8)

        self.note_label = QLabel(NOTE_NAMES[self.pc])
        self.note_label.setFixedWidth(40)
        f = QFont(self.note_label.font())
        f.setBold(True)
        self.note_label.setFont(f)
        h.addWidget(self.note_label)

        self.chord_label = QLabel("-")
        self.chord_label.setFixedWidth(90)
        h.addWidget(self.chord_label)

        self.combo = QComboBox()
        self.combo.setEditable(True)
        self.combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.combo.setMinimumWidth(150)
        self.combo.addItem(NO_CHORD)
        for name in suggestions:
            self.combo.addItem(name)
        self.combo.setCurrentIndex(-1)
        edit = self.combo.lineEdit()
        edit.setPlaceholderText("pick or type, e.g. Am7")
        edit.textEdited.connect(self._on_text_edited)
        edit.returnPressed.connect(self._on_return)
        self.combo.activated.connect(self._on_activated)
        self.combo.setToolTip("Pick a suggested chord, or type any chord name (C, Am7, F#m7b5, Dsus4, C/E ...) "
                              "and press Enter.")
        h.addWidget(self.combo, 1)

        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setFixedWidth(72)
        self.reset_btn.setProperty("kind", "ghost")
        self.reset_btn.setToolTip("Go back to the preset's chord for this note.")
        self.reset_btn.clicked.connect(lambda _=False: self.reset.emit(self.pc))
        h.addWidget(self.reset_btn)

        self._invalid = False
        self.sig: tuple | None = None

    # -- text handling ----------------------------------------------------------

    def is_invalid(self) -> bool:
        return self._invalid

    def set_invalid(self, bad: bool, message: str = "") -> None:
        self._invalid = bool(bad)
        themed(self.combo.lineEdit(), EDIT_BAD if bad else "")
        self.combo.setToolTip(message if bad else
                              "Pick a suggested chord, or type any chord name (C, Am7, F#m7b5, Dsus4, C/E ...) "
                              "and press Enter.")

    def _check(self, text: str) -> str | None:
        """Error text for a bad chord name, None when it is fine (or the 'No chord' choice)."""
        t = text.strip()
        if not t or t.lower() == NO_CHORD.lower():
            return None
        try:
            parse_chord(t)
        except ValueError as exc:
            return f"Not a chord: {exc}"
        return None

    @guarded
    def _on_text_edited(self, text: str) -> None:
        err = self._check(text)
        self.set_invalid(err is not None, err or "")

    @guarded
    def _on_return(self) -> None:
        self.commit(self.combo.lineEdit().text())

    @guarded
    def _on_activated(self, index: int) -> None:
        if index >= 0:
            self.commit(self.combo.itemText(index))

    def commit(self, text: str) -> bool:
        """Send a typed / picked chord (False and a red field when it is not a chord)."""
        t = text.strip()
        if not t:
            return False
        if t.lower() == NO_CHORD.lower():
            self.set_invalid(False)
            self.chosen.emit(self.pc, NO_CHORD)
            return True
        err = self._check(t)
        if err is not None:
            self.set_invalid(True, err)
            return False
        self.set_invalid(False)
        self.chosen.emit(self.pc, t)
        return True

    # -- display ----------------------------------------------------------------

    def show_chord(self, chord: str | None, is_override: bool, override_name: str | None) -> None:
        sig = (chord, is_override, override_name)
        if sig == self.sig:
            return
        self.sig = sig
        self.chord_label.setText(chord if chord else "-")
        f = QFont(self.chord_label.font())
        f.setBold(bool(is_override))
        self.chord_label.setFont(f)
        themed(self.chord_label, f"color:{TERTIARY_TEXT};" if is_override else "")
        self.chord_label.setToolTip("Custom chord for this note." if is_override else "From the preset.")
        self.reset_btn.setEnabled(bool(is_override))
        shown = (override_name if override_name else NO_CHORD) if is_override else ""
        _quiet(self.combo, self.combo.setCurrentIndex, -1)
        _quiet(self.combo.lineEdit(), self.combo.lineEdit().setText, shown)
        self.set_invalid(False)

    def is_lit(self) -> bool:
        return self._lit

    def set_lit(self, lit: bool) -> None:
        """Highlight the row of the chord sounding now. Painted (a stylesheet change would re-polish the row
        on every chord change, which is the slowest thing the poll did)."""
        lit = bool(lit)
        if lit != self._lit:
            self._lit = lit
            self.update()

    @guarded
    def paintEvent(self, event) -> None:
        if not self._lit:
            return
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor("tertiary_weak"))
            p.drawRoundedRect(QRectF(self.rect()), 10, 10)
        finally:
            p.end()


class ChordsTab(QWidget):
    chordsToggled = pyqtSignal(bool)
    channelChanged = pyqtSignal(int)        # 1-16
    bendToggled = pyqtSignal(bool)
    presetChanged = pyqtSignal(str)
    overrideChosen = pyqtSignal(int, str)   # pc, chord text or NO_CHORD
    rowReset = pyqtSignal(int)
    allReset = pyqtSignal()
    voicingChanged = pyqtSignal(dict)
    suggestRequested = pyqtSignal()
    suggestionApplied = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._key_sig: tuple | None = None
        self._pcs: tuple = ()
        self.rows: dict[int, ChordRow] = {}
        self._lit_pc: int | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 14)
        outer.setSpacing(14)

        # -- top controls
        box = QGroupBox("Chords")
        t = QHBoxLayout(box)
        t.setSpacing(16)
        self.chords_check = ToggleSwitch("Chords on")
        self.chords_check.setToolTip("Play a chord under every note you sing (on its own MIDI channel).")
        self.chords_check.toggled.connect(self._on_chords)
        t.addWidget(self.chords_check)
        t.addWidget(QLabel("MIDI ch"))
        self.channel_spin = _spin(1, 16, 2, 90)
        self.channel_spin.setToolTip("MIDI channel for the chords (same setting as on the Assign tab).")
        self.channel_spin.valueChanged.connect(self._on_channel)
        t.addWidget(self.channel_spin)
        self.bend_check = ToggleSwitch("Chord bend")
        self.bend_check.setToolTip("Let the chords follow the pitch-bend of your voice (the whole chord bends).")
        self.bend_check.toggled.connect(self._on_bend)
        t.addWidget(self.bend_check)
        t.addWidget(QLabel("Preset"))
        self.preset_combo = QComboBox()
        for name in PRESETS:
            self.preset_combo.addItem(name)
        self.preset_combo.setToolTip("Which chord each note of the key plays unless you pick your own below.")
        self.preset_combo.currentIndexChanged.connect(self._on_preset)
        t.addWidget(self.preset_combo)
        t.addStretch(1)
        outer.addWidget(box)

        body = QHBoxLayout()
        body.setSpacing(18)

        # -- mapping table
        left = QGroupBox("Chord for each note of the key")
        lv = QVBoxLayout(left)
        lv.setSpacing(4)
        head = QHBoxLayout()
        head.setContentsMargins(6, 0, 6, 0)
        head.setSpacing(8)
        for text, width in (("Note", 40), ("Plays", 90)):
            lab = QLabel(text)
            themed(lab, f"color:{DIM};")
            lab.setFixedWidth(width)
            head.addWidget(lab)
        lab = QLabel("Choose a chord (or type one)")
        themed(lab, f"color:{DIM};")
        head.addWidget(lab, 1)
        self.reset_all_btn = QPushButton("Reset all")
        self.reset_all_btn.setToolTip("Remove every custom chord and go back to the preset.")
        self.reset_all_btn.clicked.connect(lambda _=False: self.allReset.emit())
        head.addWidget(self.reset_all_btn)
        lv.addLayout(head)
        self.rows_host = QWidget()
        self.rows_layout = QVBoxLayout(self.rows_host)
        self.rows_layout.setContentsMargins(0, 0, 0, 0)
        self.rows_layout.setSpacing(2)
        lv.addWidget(self.rows_host)
        self.empty_label = QLabel("Pick a key on the Key tab (or sing a few phrases with auto key on) to see "
                                  "which chord each note plays.")
        self.empty_label.setWordWrap(True)
        themed(self.empty_label, f"color:{DIM};")
        lv.addWidget(self.empty_label)
        lv.addStretch(1)
        body.addWidget(left, 1)

        # -- right column
        right = QVBoxLayout()
        right.setSpacing(14)

        live = QGroupBox("Playing now")
        liv = QVBoxLayout(live)
        self.live_label = QLabel("-")
        themed(self.live_label, f"font-size:22px; font-weight:700; color:{TEXT};")
        liv.addWidget(self.live_label)
        self.live_notes = QLabel("")
        themed(self.live_notes, f"color:{DIM};")
        liv.addWidget(self.live_notes)
        right.addWidget(live)

        voi = QGroupBox("Voicing")
        vv = QVBoxLayout(voi)
        vv.setSpacing(6)
        self.follow_check = ToggleSwitch("Follow")
        self.follow_check.setToolTip("On: the chord sits around the octave you sing.\n"
                                     "Off: the chord stays in a fixed octave (set by Shift).")
        self.follow_check.toggled.connect(self._on_voicing)
        vv.addWidget(self.follow_check)
        row = QHBoxLayout()
        row.addWidget(QLabel("Shift (octaves)"))
        self.shift_spin = _spin(-2, 2, 0, 90)
        self.shift_spin.setToolTip("Move the chord up or down by octaves.")
        self.shift_spin.valueChanged.connect(self._on_voicing)
        row.addWidget(self.shift_spin)
        row.addStretch(1)
        vv.addLayout(row)
        vv.addWidget(QLabel("Inversion"))
        row = QHBoxLayout()
        self.inversion_combo = SegmentedSwitch()
        for label, data in INVERSIONS:
            self.inversion_combo.addItem(label, data)
        self.inversion_combo.setToolTip("Which chord note is lowest. 3rd needs a chord with four or more notes.")
        self.inversion_combo.currentIndexChanged.connect(self._on_voicing)
        row.addWidget(self.inversion_combo, 1)
        vv.addLayout(row)
        vv.addWidget(QLabel("Spread"))
        row = QHBoxLayout()
        self.spread_combo = SegmentedSwitch()
        for label, data in SPREADS:
            self.spread_combo.addItem(label, data)
        self.spread_combo.setToolTip("Close = notes packed together, Open = one note dropped an octave, "
                                     "Wide = lowest note an octave down.")
        self.spread_combo.currentIndexChanged.connect(self._on_voicing)
        row.addWidget(self.spread_combo, 1)
        vv.addLayout(row)
        self.bass_check = ToggleSwitch("Add sung note as bass")
        self.bass_check.setToolTip("Also play the note you sing, an octave or two below the chord.")
        self.bass_check.toggled.connect(self._on_voicing)
        vv.addWidget(self.bass_check)
        right.addWidget(voi)

        sug = QGroupBox("Suggest")
        sv = QVBoxLayout(sug)
        sv.setSpacing(6)
        self.suggest_btn = QPushButton("Suggest chords for my melody")
        self.suggest_btn.setProperty("kind", "primary")
        self.suggest_btn.setToolTip("Propose a chord for each note, from what auto key has heard you sing.")
        self.suggest_btn.clicked.connect(lambda _=False: self.suggestRequested.emit())
        sv.addWidget(self.suggest_btn)
        self.hint_label = QLabel("")
        self.hint_label.setWordWrap(True)
        themed(self.hint_label, f"color:{WARN};")
        self.hint_label.hide()
        sv.addWidget(self.hint_label)
        self.preview_box = QFrame()
        themed(self.preview_box, f"QFrame#preview {{ background:{RECESS}; border:1px solid {LINE};"
                                 f" border-radius:12px; }}")
        self.preview_box.setObjectName("preview")
        pv = QVBoxLayout(self.preview_box)
        pv.setContentsMargins(8, 6, 8, 6)
        pv.setSpacing(6)
        self.preview_label = QLabel("")
        self.preview_label.setTextFormat(Qt.TextFormat.RichText)
        self.preview_label.setWordWrap(True)
        pv.addWidget(self.preview_label)
        prow = QHBoxLayout()
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setProperty("kind", "primary")
        self.apply_btn.clicked.connect(self._on_apply)
        prow.addWidget(self.apply_btn)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.hide_proposal)
        prow.addWidget(self.cancel_btn)
        prow.addStretch(1)
        pv.addLayout(prow)
        self.preview_box.hide()
        sv.addWidget(self.preview_box)
        right.addWidget(sug)
        right.addStretch(1)

        rw = QWidget()
        rw.setLayout(right)
        rw.setFixedWidth(330)
        body.addWidget(rw)
        outer.addLayout(body, 1)

    # -- user actions -----------------------------------------------------------

    @guarded
    def _on_chords(self, on: bool) -> None:
        self.chordsToggled.emit(bool(on))

    @guarded
    def _on_channel(self, value: int) -> None:
        self.channelChanged.emit(int(value))

    @guarded
    def _on_bend(self, on: bool) -> None:
        self.bendToggled.emit(bool(on))

    @guarded
    def _on_preset(self, *_) -> None:
        self.presetChanged.emit(self.preset_combo.currentText())

    def voicing_values(self) -> dict:
        return {"follow": self.follow_check.isChecked(), "shift": self.shift_spin.value(),
                "inversion": int(self.inversion_combo.currentData()),
                "spread": self.spread_combo.currentData(), "bass": self.bass_check.isChecked()}

    @guarded
    def _on_voicing(self, *_) -> None:
        self.voicingChanged.emit(self.voicing_values())

    @guarded
    def _on_apply(self, *_) -> None:
        self.suggestionApplied.emit()

    # -- feeding state in -------------------------------------------------------

    def set_controls(self, enabled: bool, channel: int, bend: bool, preset: str) -> None:
        _quiet(self.chords_check, self.chords_check.setChecked, bool(enabled))
        _quiet(self.channel_spin, self.channel_spin.setValue, max(1, min(16, int(channel) + 1)))
        _quiet(self.bend_check, self.bend_check.setChecked, bool(bend))
        i = self.preset_combo.findText(preset)
        if i >= 0:
            _quiet(self.preset_combo, self.preset_combo.setCurrentIndex, i)

    def set_voicing(self, v) -> None:
        _quiet(self.follow_check, self.follow_check.setChecked, bool(v.follow))
        _quiet(self.shift_spin, self.shift_spin.setValue, max(-2, min(2, int(v.shift))))
        i = self.inversion_combo.findData(int(v.inversion))
        if i >= 0:
            _quiet(self.inversion_combo, self.inversion_combo.setCurrentIndex, i)
        i = self.spread_combo.findData(str(v.spread))
        if i >= 0:
            _quiet(self.spread_combo, self.spread_combo.setCurrentIndex, i)
        _quiet(self.bass_check, self.bass_check.setChecked, bool(v.bass))

    def set_table(self, key: tuple, table, overrides) -> None:
        """key = (root, scale, custom); table = ((pc, chord name or None), ...); overrides = ((pc, name|None), ...)"""
        table = tuple(table or ())
        ov = {int(pc): name for pc, name in (overrides or ())}
        pcs = tuple(int(pc) for pc, _ in table)
        sig = (tuple(key), pcs)
        if sig != self._key_sig:
            self._rebuild(key, pcs)
            self._key_sig = sig
        for pc, name in table:
            row = self.rows.get(int(pc))
            if row is not None:
                row.show_chord(name, int(pc) in ov, ov.get(int(pc)))
        self.reset_all_btn.setEnabled(bool(ov))
        self.empty_label.setVisible(not pcs)

    def _rebuild(self, key: tuple, pcs: tuple) -> None:
        for row in self.rows.values():
            self.rows_layout.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        self.rows = {}
        self._lit_pc = None
        root, scale, custom = key
        for pc in pcs:
            try:
                names = [c.name() for c in suggestions_for_note(pc, root, scale, custom, n=SUGGEST_COUNT)]
            except Exception:
                log.exception("chord suggestions failed for %s", pc)
                names = []
            row = ChordRow(pc, names)
            row.chosen.connect(self.overrideChosen)
            row.reset.connect(self.rowReset)
            self.rows_layout.addWidget(row)
            self.rows[pc] = row

    def set_live(self, chord: str | None, notes, sung_pc: int | None) -> None:
        if chord:
            self.live_label.setText(chord)
            self.live_notes.setText(chord_notes_text(notes))
        else:
            self.live_label.setText("-")
            self.live_notes.setText("No chord sounding")
        lit = None
        if chord:
            if sung_pc is not None and sung_pc in self.rows:
                lit = sung_pc
            else:
                lit = next((pc for pc, r in self.rows.items() if r.sig and r.sig[0] == chord), None)
        if lit != self._lit_pc:
            if self._lit_pc in self.rows:
                self.rows[self._lit_pc].set_lit(False)
            if lit is not None:
                self.rows[lit].set_lit(True)
            self._lit_pc = lit

    # -- suggestion preview -----------------------------------------------------

    def show_hint(self, text: str) -> None:
        self.preview_box.hide()
        self.hint_label.setText(text)
        self.hint_label.show()

    def show_proposal(self, pairs) -> None:
        """pairs = [(note name, chord name), ...]"""
        self.hint_label.hide()
        body = "&nbsp;&nbsp; ".join(f"<b>{n}</b> &rarr; {c}" for n, c in pairs)
        self.preview_label.setText("Proposed chords:<br>" + body)
        self.preview_box.show()

    def hide_proposal(self, *_) -> None:
        self.preview_box.hide()
        self.hint_label.hide()
