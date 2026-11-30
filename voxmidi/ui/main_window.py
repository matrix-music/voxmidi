"""VoxMIDI main window: device setup, the Play tab (triggers, pitch wheel, expression cluster, piano), the other
tabs and the status bar. The look is docs/ui-style.md (v2, "studio console")."""

from __future__ import annotations

import html
import json
import logging
import re
import sys
import time

from PyQt6.QtCore import QLocale, QSettings, Qt, QTimer
from PyQt6.QtWidgets import (QComboBox, QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                             QMainWindow, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSpinBox,
                             QVBoxLayout, QWidget)

from ..audio import devices as _devices
from ..audio import engine as _engine_mod
from ..audio.analyzer import KeySettings
from ..audio.engine import Engine, EngineState
from ..chords.mapping import PRESETS as CHORD_PRESETS
from ..dsp.notes import NOTE_NAMES
from ..dsp.scales import CUSTOM, SCALE_NAMES, pitch_class_mask
from ..expression.trackers import DEFAULT_CONFIGS, TRACKERS
from ..midi import output as _midi_output
from ..triggers.bank import MAX_TRIGGERS
from .capture_ui import CaptureMixin
from .chords_tab import NO_CHORD, SUGGEST_HINT, ChordsTab, chord_notes_text
from .expression_ui import AssignTab, ExpressionCluster
from .guard import guarded
from .key_tab import KeyTab
from . import motion
from .note_wheel import NoteWheel
from .workspace import WorkspaceMixin
from .piano import PianoKeyboard
from .theme import FAINT, LINE, MUTED, TEXT, themed
from .trigger_ui import AddPad, TriggerCard, TriggerPad
from .widgets import (ActivityLight, AlertLabel, ChipToggle, DeviceChip, DotToggle, ElidedLabel, FolderTabWidget,
                      GlyphButton, InputMeter, Knob, LogoMark, Popover, RunButton, SegmentedSwitch, StatusDot,
                      ToggleSwitch, Toast, TopBar, make_scroll_transparent, pop_in)

log = logging.getLogger(__name__)

NO_PORT = "(none)"
GATE_MIN_DB, GATE_MAX_DB, GATE_DEFAULT_DB = -80, -20, -50
GAIN_KNOB_MIN, GAIN_KNOB_MAX = -24, 60          # the Input gain knob counts half decibels: -12 .. +30 dB
SCALES_UI = tuple(s for s in SCALE_NAMES if s != CUSTOM)
ERROR_HOLD_S = 12.0
SETTINGS_VERSION = 2
STICKINESS_DEFAULT = 50
BEND_RANGE_DEFAULT = 2
TRIG_CHANNEL_DEFAULT = 10      # 1-based, the General MIDI drum channel
TRIG_WINDOW_MIN_MS, TRIG_WINDOW_MAX_MS, TRIG_WINDOW_DEFAULT_MS = 4, 20, 8
TRIG_WINDOW_APPLY_MS = 150     # debounce: re-analysing every take per knob tick would stutter
TOP_BAR_HEIGHT = 50
TRIG_ZONE_WIDTH = 194
TRIG_ZONE_MAX_WIDTH = 330
EXPRESSION_WIDTH = 232
EXPRESSION_MAX_WIDTH = 300
BEND_MODES_UI = (("IntelliBend", "intellibend"), ("TruBend", "trubend"))
# After the user changes the key / mutes, ignore the engine's (briefly stale) echo of them.
USER_ACTION_HOLD_S = 0.6
AUTO_KEY_LOCK_S = float(getattr(_engine_mod, "AUTO_KEY_MIN_VOICED_S", 3.0))

BANNER_HTML = (
    "<b>No MIDI port found.</b> VoxMIDI needs a virtual MIDI cable to reach your DAW:"
    "<ol style='margin-top:2px;margin-bottom:0'>"
    "<li>Install <b>loopMIDI</b> (Tobias Erichsen).</li>"
    "<li>In loopMIDI, type the name <b>VoxMIDI</b> and press the <b>+</b> button.</li>"
    "<li>In FL Studio open <b>Options &gt; MIDI Settings</b> and enable that port under <b>Input</b>.</li>"
    "<li>Come back here and press <b>Refresh</b>.</li>"
    "</ol>"
)
BANNER_TEXT = ("<b>No MIDI port found.</b> VoxMIDI needs a virtual MIDI cable (loopMIDI) to reach your DAW: make a "
               "port named <b>VoxMIDI</b> there, enable it in FL Studio under <b>Options &gt; MIDI Settings</b>, "
               "then press <b>Refresh</b> in the device menu (top right). Hover for the steps.")


if sys.platform == "darwin":
    BANNER_HTML = BANNER_TEXT = ("<b>No MIDI output selected.</b> Choose <b>VoxMIDI (Virtual MIDI)</b> "
                                 "in the MIDI output menu, then select VoxMIDI as an input in your DAW. "
                                 "Built-in sounds also work without a DAW.")


class MainWindow(WorkspaceMixin, CaptureMixin, QMainWindow):
    def __init__(self, engine: Engine | None = None, *, settings: QSettings | None = None,
                 list_inputs=None, default_input=None, list_ports=None, find_virtual_port=None,
                 autostart_timers: bool = True, trigger_path: str | None = None,
                 profiles_folder: str | None = None, list_outputs=None, takes_folder: str | None = None):
        super().__init__()
        self.setWindowTitle("VoxMIDI")
        self.engine = engine or Engine()
        self.settings = settings if settings is not None else QSettings("VoxMIDI", "VoxMIDI")
        self._read_reduce_motion()          # before any widget exists: they build in the right motion mode
        self._intro_enabled = bool(autostart_timers)   # the pane pop-in plays in the real app only
        self._intro_done = False
        self._intro_anims: list = []
        self.toast = None
        # Providers are looked up late so tests (and monkeypatching) can swap them.
        self._list_inputs = list_inputs or (lambda: _devices.list_inputs())
        self._default_input = default_input or (lambda: _devices.default_input())
        self._list_ports = list_ports or (lambda: _midi_output.list_ports())
        self._find_virtual_port = find_virtual_port or (lambda: _midi_output.find_virtual_port())
        self._inputs: list = []
        self._ui_error = ""
        self._ui_error_until = 0.0
        self._restoring = True
        self._muted_pcs: frozenset = frozenset()
        self._muted_notes: frozenset = frozenset()
        self._key_hold_until = 0.0   # ignore the engine's key echo until then (user just acted)
        self._mute_hold_until = 0.0
        self._shown_key: tuple | None = None  # (root, scale, custom) currently drawn on wheel / piano
        self._key_now: tuple = (0, "Chromatic", None)  # (root, scale, custom) last applied / chosen key
        self._sugg_sig: tuple = ()
        self._suggestions: list = []
        # Triggers
        self._trigger_path = trigger_path       # None = the engine's default %LOCALAPPDATA% file
        self._triggers_ok = True                # False after a failed load: do not overwrite on close
        self._autostart = bool(autostart_timers)
        self._cards: dict[int, TriggerCard] = {}
        self._pads: dict[int, TriggerPad] = {}
        self._card_ids: tuple = ()
        self._pad_ids: tuple = ()
        self._trig_sig: tuple | None = None
        self._last_hit_seq = None
        self._prev_training_id: int | None = None
        # Trackers
        self._vowels_cal_prev: tuple | None = None
        # Chords
        self._chords_hold_until = 0.0      # ignore the engine's (briefly stale) chord-control echo until then
        self._chord_proposal: dict = {}
        # built-in sound, profiles, Notes mode, setup wizard, settings
        self._init_workspace(profiles_folder, list_outputs)
        self._init_capture(takes_folder)     # MIDI Capture (Rec button, take sheet, takes folder)
        self._sound_error = ""

        self._build_ui()
        self._load_devices()
        self._load_outputs()
        self._refresh_ports(initial=True)
        self._load_triggers()
        self._restore_settings()
        self._restore_trackers()
        self._mirror_to_assign()
        self._restoring = False
        self._apply_all_to_engine()
        self._restore_chords()
        self._update_banner()
        self._sync_run_button()
        self._update_status()
        self._refresh_device_chip()
        self._refresh_profile_button()
        self._mark_profile_clean()

        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(33)
        self.poll_timer.timeout.connect(self._poll)
        self.status_timer = QTimer(self)
        self.status_timer.setInterval(500)
        self.status_timer.timeout.connect(self._update_status)
        self.pad_timer = QTimer(self)      # runs only while a pad is fading
        self.pad_timer.setInterval(16)
        self.pad_timer.timeout.connect(self._tick_pads)
        self.window_timer = QTimer(self)   # debounces the classification-window slider
        self.window_timer.setSingleShot(True)
        self.window_timer.setInterval(TRIG_WINDOW_APPLY_MS)
        self.window_timer.timeout.connect(self._apply_window)
        self.chord_save_timer = QTimer(self)   # re-saves chord settings once a running engine has applied an edit
        self.chord_save_timer.setSingleShot(True)
        self.chord_save_timer.setInterval(400)
        self.chord_save_timer.timeout.connect(self._save_settings)
        if autostart_timers:
            self.poll_timer.start()
            self.status_timer.start()

    # -- construction ---------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        central.setFocusPolicy(Qt.FocusPolicy.ClickFocus)   # takes the first focus, so no button shows a ring at start
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top bar (window colour): our mark, the profile browser, then device chip, status, gear, PANIC, Start/Stop
        self.run_btn = RunButton("Start")
        self.run_btn.clicked.connect(self._on_run_clicked)
        self.top_bar = TopBar(self.run_btn)
        self.top_bar.setFixedHeight(TOP_BAR_HEIGHT)
        bar = QHBoxLayout(self.top_bar)
        bar.setContentsMargins(16, 5, 16, 5)
        bar.setSpacing(10)
        bar.addWidget(LogoMark(26))
        mark = QLabel("VoxMIDI")
        themed(mark, "font-size:16px; font-weight:700;")
        bar.addWidget(mark)
        bar.addSpacing(10)
        bar.addWidget(self._build_profile_browser())
        bar.addStretch(1)
        self._build_device_chip(bar)
        bar.addSpacing(2)
        self.status_dot = StatusDot(7)
        bar.addWidget(self.status_dot)
        self.status_text = QLabel("Stopped")
        themed(self.status_text, f"font-size:13px; font-weight:600; color:{MUTED};")
        self.status_text.setMinimumWidth(58)
        bar.addWidget(self.status_text)
        bar.addWidget(self._build_gear_button())
        self.panic_btn = QPushButton("PANIC")
        self.panic_btn.setProperty("kind", "danger")
        self.panic_btn.setToolTip("All notes off, right now.")
        self.panic_btn.clicked.connect(self._on_panic_clicked)
        bar.addWidget(self.panic_btn)
        self._build_capture_controls(bar)
        bar.addWidget(self.run_btn)
        root.addWidget(self.top_bar)

        body = QWidget()
        bv = QVBoxLayout(body)
        bv.setContentsMargins(12, 0, 12, 8)
        bv.setSpacing(8)
        root.addWidget(body, 1)

        # Setup banner (an alert: warn colours, shakes once when it appears)
        self.banner = AlertLabel(BANNER_TEXT)
        self.banner.setToolTip(BANNER_HTML)
        bv.addWidget(self.banner)

        # Folder tabs (Play, Train, Key, Assign, Chords) on the window colour; the active one joins the panel
        self.tabs = FolderTabWidget()
        self.tabs.addTab(self._build_play_tab(), "Play")
        self.train_tab = self._build_train_tab()
        self.tabs.addTab(self.train_tab, "Train")
        self.key_tab = self._build_key_tab()
        self.tabs.addTab(self.key_tab_scroll, "Key")
        self.assign_tab = self._build_assign_tab()
        self.tabs.addTab(self.assign_scroll, "Assign")
        self.chords_tab = self._build_chords_tab()
        self.tabs.addTab(self.chords_scroll, "Chords")
        bv.addWidget(self.tabs, 1)

        self._build_status_bar()
        self._build_capture_sheet(central)
        self.toast = Toast(central)
        self._connect_workspace()
        self.setMinimumSize(960, 660)
        self.resize(1000, 700)

    # -- top bar: device chip and its popover -----------------------------------

    def _build_device_chip(self, bar: QHBoxLayout) -> None:
        """The input-device chip. Click: a compact popover with Input, Exclusive, MIDI out and Refresh (the widgets
        keep the names they had when they sat in a strip under the bar)."""
        self.device_chip = DeviceChip()
        self.device_chip.setToolTip("Input device and MIDI output")
        bar.addWidget(self.device_chip)
        pop = Popover(self)
        pop.setFixedWidth(430)
        self.device_popover = pop
        title = QLabel("Audio and MIDI")
        themed(title, "font-size:13px; font-weight:600; color:@muted@;")
        pop.body.addWidget(title)

        def caption(text: str) -> QLabel:
            lab = QLabel(text)
            themed(lab, f"color:{MUTED}; font-size:12px; font-weight:600;")
            lab.setFixedWidth(58)
            return lab

        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(caption("Input"))
        self.input_combo = QComboBox()
        self.input_combo.setMinimumWidth(220)
        self.input_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.input_combo.setMinimumContentsLength(14)
        self.input_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.input_combo.currentIndexChanged.connect(self._on_device_changed)
        row.addWidget(self.input_combo, 1)
        pop.body.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addSpacing(68)
        self.exclusive_check = ToggleSwitch("Exclusive")
        self.exclusive_check.setToolTip("Exclusive mode (WASAPI): the lowest latency, but no other program can "
                                        "use this microphone.")
        self.exclusive_check.toggled.connect(self._on_exclusive_toggled)
        row.addWidget(self.exclusive_check)
        if sys.platform == "darwin":
            self.exclusive_check.hide()
        row.addStretch(1)
        pop.body.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(caption("MIDI out"))
        self.port_combo = QComboBox()
        self.port_combo.setMinimumWidth(150)
        self.port_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.port_combo.setMinimumContentsLength(10)
        self.port_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.port_combo.currentIndexChanged.connect(self._on_port_changed)
        row.addWidget(self.port_combo, 1)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self._on_refresh_clicked)
        row.addWidget(self.refresh_btn)
        pop.body.addLayout(row)
        self.device_chip.clicked.connect(self._open_device_popover)
        pop.closed.connect(self._device_popover_closed)

    @guarded
    def _open_device_popover(self, *_) -> None:
        self.device_chip.set_open(True)
        self.device_popover.show_below(self.device_chip, "right")

    @guarded
    def _device_popover_closed(self) -> None:
        self.device_chip.set_open(False)

    @staticmethod
    def _short_device(label: str) -> str:
        """'Microphone (USB Headset)  [WASAPI]' -> 'USB Headset' (the chip is small)."""
        t = " ".join(str(label).split())
        t = re.sub(r"\s*\[[^\]]*\]\s*$", "", t)
        m = re.fullmatch(r"(?:Microphone|Mic|Line In|Input)\s*\((.*)\)", t, re.IGNORECASE)
        if m:
            t = m.group(1)
        return t if len(t) <= 26 else t[:25] + "…"

    def _refresh_device_chip(self) -> None:
        text = self.input_combo.currentText()
        self.device_chip.setText(self._short_device(text) if text else "No input")
        port = self.port_combo.currentData()
        self.device_chip.setToolTip(f"Input: {text or 'none'}\nMIDI out: {port or '(none)'}\nClick to change.")
        self.device_chip.updateGeometry()
        self.device_chip.update()

    # -- the Play tab -------------------------------------------------------------

    def _build_play_tab(self) -> QWidget:
        page = QWidget()
        h = QHBoxLayout(page)
        h.setContentsMargins(12, 14, 14, 14)
        h.setSpacing(10)
        self.meter = InputMeter(gate_min=GATE_MIN_DB, gate_max=GATE_MAX_DB)
        self.meter.gateChanged.connect(self._on_meter_gate)
        h.addWidget(self.meter)
        self.trigger_zone = self._build_trigger_zone()
        h.addWidget(self.trigger_zone, 3)
        line = QFrame()
        line.setFixedWidth(1)
        themed(line, f"background:{LINE}; border:0;")
        h.addWidget(line)
        self.pitch_zone = self._build_pitch_zone()
        h.addWidget(self.pitch_zone, 10)
        return page

    def _build_trigger_zone(self) -> QWidget:
        zone = QWidget()
        zone.setMinimumWidth(TRIG_ZONE_WIDTH)          # grows with a bigger window, up to a limit
        zone.setMaximumWidth(TRIG_ZONE_MAX_WIDTH)
        v = QVBoxLayout(zone)
        v.setContentsMargins(0, 14, 0, 0)       # the "Triggers" title sits on the same line as the "Pitch" title
        v.setSpacing(10)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.triggers_check = DotToggle("Triggers", role="secondary", px=15)
        self.triggers_check.setChecked(True)
        self.triggers_check.setToolTip("Turn all trigger (drum) output on or off. Click the dot to switch.")
        self.triggers_check.toggled.connect(self._on_triggers_toggled)
        row.addWidget(self.triggers_check)
        row.addStretch(1)
        self.play_add_btn = QPushButton("+")
        self.play_add_btn.setProperty("kind", "plus")
        self.play_add_btn.setToolTip("Add a sound (a trigger) and go to the Train tab to record it.")
        self.play_add_btn.clicked.connect(lambda _=False: self._add_trigger(jump=True))
        row.addWidget(self.play_add_btn)
        v.addLayout(row)

        self.pad_host = QWidget()
        self.pad_grid = QGridLayout(self.pad_host)
        self.pad_grid.setContentsMargins(0, 0, 0, 0)
        self.pad_grid.setSpacing(8)
        for r in range(MAX_TRIGGERS // 2):
            self.pad_grid.setRowStretch(r, 1)
        for c in range(2):
            self.pad_grid.setColumnStretch(c, 1)
        self.add_slot = AddPad("Add a sound")
        self.add_slot.setToolTip("Add a sound (a trigger) and go to the Train tab to record it.")
        self.add_slot.clicked.connect(lambda _=False: self._add_trigger(jump=True))
        self.pad_grid.addWidget(self.add_slot, 0, 0)         # the first empty slot (moves on as pads are added)
        v.addWidget(self.pad_host, 1)

        self.pad_empty_label = QLabel("No sounds yet.\n+ Add a sound, then record it on the Train tab.")
        self.pad_empty_label.setWordWrap(True)
        themed(self.pad_empty_label, f"color:{MUTED}; font-size:12px;")
        v.addWidget(self.pad_empty_label)
        self.trig_stats_label = QLabel("")
        themed(self.trig_stats_label, f"color:{FAINT}; font-size:12px;")
        v.addWidget(self.trig_stats_label)
        return zone

    def _make_knob(self, label: str, size: str, lo: int, hi: int, default: int, fmt, tip: str = "",
                   role: str = "primary") -> Knob:
        k = Knob(label, size, role=role)
        k.setRange(lo, hi)
        k.setDefault(default)
        k.setValue(default)
        k.setFormatter(fmt)
        k.setToolTip((tip + "\n" if tip else "") + "Right-click (or Enter) to type a value.")
        return k

    def _build_pitch_zone(self) -> QWidget:
        zone = QWidget()
        v = QVBoxLayout(zone)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)

        # header: the Pitch dot-toggle, the chord now playing, and the three small knobs
        head = QHBoxLayout()
        head.setSpacing(14)
        self.pitch_check = DotToggle("Pitch", role="primary", px=15)
        self.pitch_check.setChecked(True)
        self.pitch_check.setToolTip("Turn melody (note) output on or off. Click the dot to switch.")
        self.pitch_check.toggled.connect(self._on_pitch_toggled)
        head.addWidget(self.pitch_check)
        self.chord_label = ElidedLabel("", token="tertiary_text", px=14)
        self.chord_label.setToolTip("The chord playing now (turn chords on here or on the Chords tab).")
        head.addWidget(self.chord_label, 1)
        self.gain_knob = self._make_knob(
            "Input gain", "S", GAIN_KNOB_MIN, GAIN_KNOB_MAX, 0, lambda x: f"{x / 2.0:+.1f} dB",
            "Software gain before the pitch analysis (the setup wizard sets it for you).\n"
            "Drag, scroll or use the arrow keys; double-click to reset.")
        self.gain_knob.setValueParser(lambda db: db * 2.0)    # the knob counts half decibels
        self.gain_knob.valueChanged.connect(self._on_gain_knob)
        head.addWidget(self.gain_knob)
        self.gate_slider = self._make_knob(
            "Gate", "S", GATE_MIN_DB, GATE_MAX_DB, GATE_DEFAULT_DB, lambda x: f"{x} dB",
            "Noise gate: quieter than this is ignored. You can also drag the tick on the level meter.")
        self.gate_slider.valueChanged.connect(self._on_gate_changed)
        head.addWidget(self.gate_slider)
        tip = ("Stickiness: how close you must get to another note, and for how long, before it switches.\n"
               "It matters on slides, scoops and wide vibrato - clean, steady notes sound the same at any setting.\n"
               "Higher = notes hold through wobbles but change slower. Lower = fastest changes, more flicker.")
        self.stickiness_slider = self._make_knob("Stickiness", "S", 0, 100, STICKINESS_DEFAULT,
                                                 lambda x: f"{x}%", tip)
        self.stickiness_slider.valueChanged.connect(self._on_stickiness_changed)
        head.addWidget(self.stickiness_slider)
        v.addLayout(head)

        # the wheel and the expression cluster
        mid = QHBoxLayout()
        mid.setSpacing(10)
        self.wheel = NoteWheel()
        self.wheel.pcClicked.connect(self._on_pc_clicked)
        self.wheel.setToolTip("Click a note to mute it (it is never output). Click again to unmute.")
        mid.addWidget(self.wheel, 3)
        self.expression = ExpressionCluster()
        self.expression.setMinimumWidth(EXPRESSION_WIDTH)
        self.expression.setMaximumWidth(EXPRESSION_MAX_WIDTH)
        self.tracker_meters = self.expression.meters
        for name, m in self.tracker_meters.items():
            m.clicked.connect(self._on_meter_clicked)
            m.editRequested.connect(self._on_meter_edit)
        mid.addWidget(self.expression, 1)
        v.addLayout(mid, 1)

        v.addLayout(self._build_control_row())
        self.piano = PianoKeyboard()
        self.piano.noteClicked.connect(self._on_note_clicked)
        v.addWidget(self.piano)
        return zone

    @staticmethod
    def _vsep() -> QFrame:
        line = QFrame()
        line.setFixedSize(1, 20)
        themed(line, f"background:{LINE}; border:0;")
        return line

    @staticmethod
    def _small_caption(text: str) -> QLabel:
        lab = QLabel(text)
        themed(lab, f"color:{MUTED}; font-size:12px; font-weight:600;")
        return lab

    def _build_control_row(self) -> QHBoxLayout:
        """PB (dot + range + more) | Key (root, scale, Auto, more) | Chord (dot + preset) | Oct."""
        row = QHBoxLayout()
        row.setSpacing(9)

        def group() -> QHBoxLayout:
            g = QHBoxLayout()
            g.setSpacing(5)
            return g

        # -- pitch bend
        g = group()
        self.bend_check = DotToggle("PB", role="primary")
        self.bend_check.setChecked(True)
        self.bend_check.setToolTip("Melody pitch bend (chord bend is separate). Click to switch on or off.")
        self.bend_check.toggled.connect(lambda *_: self._on_bend_changed())
        g.addWidget(self.bend_check)
        self.bend_range_spin = self._spin(1, 12, BEND_RANGE_DEFAULT)
        self.bend_range_spin.setFixedWidth(50)
        range_tip = ("Pitch-bend range in semitones. Set the same range on your instrument "
                     "(FL Studio channel settings default: 2 semitones).")
        self.bend_range_spin.setToolTip(range_tip)
        self.bend_range_spin.valueChanged.connect(lambda *_: self._on_bend_changed())
        g.addWidget(self.bend_range_spin)
        self.bend_more_btn = GlyphButton("more", "Bend mode (IntelliBend / TruBend), chord bend and MIDI channel",
                                         size=24, glyph_px=14)
        g.addWidget(self.bend_more_btn)
        row.addLayout(g)
        self.bend_popover = Popover(self)
        self.bend_popover.setFixedWidth(330)
        bt = QLabel("Pitch bend and MIDI channel")
        themed(bt, "font-size:13px; font-weight:600; color:@muted@;")
        self.bend_popover.body.addWidget(bt)
        self.bend_mode_combo = SegmentedSwitch()
        for label, data in BEND_MODES_UI:
            self.bend_mode_combo.addItem(label, data)
        mode_tip = ("IntelliBend = holds the note steady until you deliberately bend.\n"
                    "TruBend = follows your voice exactly.")
        self.bend_mode_combo.setToolTip(mode_tip)
        self.bend_mode_combo.currentIndexChanged.connect(lambda *_: self._on_bend_changed())
        self.bend_popover.body.addWidget(self.bend_mode_combo)
        self.chord_bend_check = ToggleSwitch("Chord bend")
        self.chord_bend_check.setToolTip("Let the chords follow the pitch-bend of your voice.")
        self.chord_bend_check.toggled.connect(self._on_chord_bend_toggled)
        self.bend_popover.body.addWidget(self.chord_bend_check)
        ch = QHBoxLayout()
        ch.setSpacing(10)
        ch.addWidget(self._small_caption("MIDI channel (melody)"))
        ch.addStretch(1)
        # the channel of the sung notes (the Assign tab has its twin)
        self.channel_spin = self._spin(1, 16, 1)
        self.channel_spin.setFixedWidth(84)
        self.channel_spin.setToolTip("MIDI channel for the sung notes (also on the Assign tab).")
        self.channel_spin.valueChanged.connect(self._on_channel_changed)
        ch.addWidget(self.channel_spin)
        self.bend_popover.body.addLayout(ch)
        self.bend_more_btn.clicked.connect(lambda _=False: self.bend_popover.show_below(self.bend_more_btn, "left", "above"))
        row.addWidget(self._vsep())

        # -- key
        g = group()
        self.root_combo = QComboBox()
        self.root_combo.addItems(NOTE_NAMES)
        self.root_combo.setToolTip("Key root")
        self.root_combo.currentIndexChanged.connect(self._on_key_changed)
        self.root_combo.setFixedWidth(56)
        g.addWidget(self.root_combo)
        self.scale_combo = QComboBox()
        self.scale_combo.addItems(SCALES_UI)
        self.scale_combo.setToolTip("Scale")
        self.scale_combo.currentIndexChanged.connect(self._on_key_changed)
        self.scale_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.scale_combo.setMinimumContentsLength(6)
        self.scale_combo.setMinimumWidth(98)
        self.scale_combo.setMaximumWidth(124)
        g.addWidget(self.scale_combo)
        self.auto_check = ChipToggle("Auto")
        self.auto_check.setChecked(True)
        self.auto_check.setToolTip("Listen to your singing and pick the best-fitting key automatically.\n"
                                   "Choosing a key yourself turns this off.")
        self.auto_check.toggled.connect(self._on_auto_toggled)
        g.addWidget(self.auto_check)
        self.key_more_btn = GlyphButton("more", "Key details: suggestions, re-detect, Notes mode", size=24,
                                        glyph_px=14)
        g.addWidget(self.key_more_btn)
        row.addLayout(g)
        self._build_key_popover()
        self.key_more_btn.clicked.connect(lambda _=False: self.key_popover.show_below(self.key_more_btn, "left", "above"))
        row.addWidget(self._vsep())

        # -- chords
        g = group()
        self.chords_check = DotToggle("Chord", role="tertiary")
        self.chords_check.setToolTip("Play a chord under every note you sing (set them up on the Chords tab). "
                                     "Click to switch on or off.")
        self.chords_check.toggled.connect(self._on_chords_toggled)
        g.addWidget(self.chords_check)
        self.chord_preset_combo = QComboBox()
        for name in CHORD_PRESETS:
            self.chord_preset_combo.addItem(name)
        self.chord_preset_combo.setToolTip("Which chord each note plays (more on the Chords tab).")
        self.chord_preset_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.chord_preset_combo.setMinimumContentsLength(5)
        self.chord_preset_combo.setMinimumWidth(84)
        self.chord_preset_combo.currentIndexChanged.connect(self._on_chord_preset_combo)
        g.addWidget(self.chord_preset_combo)
        row.addLayout(g)
        row.addWidget(self._vsep())

        # -- octave
        g = group()
        g.addWidget(self._small_caption("Oct"))
        self.octave_spin = self._spin(-3, 3, 0)
        self.octave_spin.setFixedWidth(52)
        self.octave_spin.setToolTip("Sing higher and shift down for faster, more accurate low notes.")
        self.octave_spin.valueChanged.connect(self._on_octave_changed)
        g.addWidget(self.octave_spin)
        row.addLayout(g)
        row.addStretch(1)
        return row

    def _build_key_popover(self) -> None:
        pop = Popover(self)
        pop.setFixedWidth(360)
        self.key_popover = pop
        title = QLabel("Key")
        themed(title, "font-size:13px; font-weight:600; color:@muted@;")
        pop.body.addWidget(title)
        self.key_label = QLabel("Chromatic")
        themed(self.key_label, f"font-size:18px; font-weight:700; color:{TEXT};")
        pop.body.addWidget(self.key_label)
        self.key_status = QLabel("")
        themed(self.key_status, f"color:{MUTED}; font-size:12px;")
        self.key_status.setWordWrap(True)
        pop.body.addWidget(self.key_status)
        row = QHBoxLayout()
        self.redetect_btn = QPushButton("Re-detect")
        self.redetect_btn.setToolTip("Forget what you sang so far and start detecting the key again (new song).")
        self.redetect_btn.clicked.connect(self._on_redetect_clicked)
        row.addWidget(self.redetect_btn)
        row.addStretch(1)
        pop.body.addLayout(row)
        cap = self._small_caption("Suggestions (fit %)")
        self.sugg_caption = cap
        pop.body.addWidget(cap)
        self.suggestion_buttons: list[QPushButton] = []
        for i in range(3):
            b = QPushButton("")
            themed(b, "QPushButton { text-align:left; padding:5px 12px; }")
            b.clicked.connect(lambda _=False, i=i: self._on_suggestion_clicked(i))
            b.hide()
            self.suggestion_buttons.append(b)
            pop.body.addWidget(b)
        cap.hide()
        self._build_notes_play(pop.body)

    # -- the Train tab ---------------------------------------------------------------

    def _build_train_tab(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(18, 16, 18, 14)
        v.setSpacing(12)

        intro = QLabel("<b>Press Record, then repeat the sound 12 times with short gaps.</b> "
                       "Each accepted take lights a circle. Voice, claps and table taps all work. "
                       "Record needs the audio running (press Start).")
        intro.setWordWrap(True)
        intro.setTextFormat(Qt.TextFormat.RichText)
        themed(intro, f"color:{MUTED};")
        self.train_intro = intro
        v.addWidget(intro)

        self.warn_label = AlertLabel("")
        self.warn_label.hide()
        v.addWidget(self.warn_label)

        holder = QWidget()
        self.cards_layout = QVBoxLayout(holder)
        self.cards_layout.setContentsMargins(0, 0, 6, 0)
        self.cards_layout.setSpacing(10)
        self.train_empty_label = QLabel("No triggers yet. Press \"+ Add trigger\" to create one.")
        themed(self.train_empty_label, f"color:{MUTED};")
        self.cards_layout.addWidget(self.train_empty_label)
        self.cards_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(holder)
        scroll.setWidgetResizable(True)
        make_scroll_transparent(scroll)
        self.cards_scroll = scroll
        v.addWidget(scroll, 1)

        row = QHBoxLayout()
        self.add_btn = QPushButton("+ Add trigger")
        self.add_btn.setProperty("kind", "primary")
        self.add_btn.setToolTip("Add a trigger (up to 8). If the audio is running it starts recording at once.")
        self.add_btn.clicked.connect(lambda _=False: self._add_trigger(jump=False))
        row.addWidget(self.add_btn)
        row.addStretch(1)
        v.addLayout(row)

        box = QGroupBox("Trigger settings")
        f = QFormLayout(box)
        f.setHorizontalSpacing(16)
        f.setVerticalSpacing(10)
        self.trig_channel_spin = self._spin(1, 16, TRIG_CHANNEL_DEFAULT)
        self.trig_channel_spin.setMaximumWidth(96)
        self.trig_channel_spin.setToolTip("MIDI channel for triggers. 10 is the General MIDI drum channel.")
        self.trig_channel_spin.valueChanged.connect(self._on_trigger_channel_changed)
        f.addRow("Triggers MIDI channel", self.trig_channel_spin)
        win_tip = ("Shorter = lower latency, longer = better at telling similar sounds apart.\n"
                   "Trigger latency = this + the audio driver buffer.")
        self.trig_window_slider = self._make_knob("", "L", TRIG_WINDOW_MIN_MS, TRIG_WINDOW_MAX_MS,
                                                  TRIG_WINDOW_DEFAULT_MS, lambda x: f"{x} ms", win_tip,
                                                  role="secondary")
        self.trig_window_slider.setAccessibleName("Classification window")
        self.trig_window_slider.valueChanged.connect(self._on_window_slider)
        lab = QLabel("Classification window")
        lab.setToolTip(win_tip)
        knob_row = QHBoxLayout()
        knob_row.setSpacing(14)
        knob_row.addWidget(self.trig_window_slider)
        hint = QLabel("Drag the knob, scroll over it, or use the arrow keys.")
        themed(hint, f"color:{MUTED}; font-size:12px;")
        knob_row.addWidget(hint)
        knob_row.addStretch(1)
        f.addRow(lab, knob_row)
        v.addWidget(box)
        return page

    @staticmethod
    def _spin(lo: int, hi: int, value: int) -> QSpinBox:
        sp = QSpinBox()
        # Qt formats spinbox numbers in the OS locale - on a Thai Windows "1" shows as a Thai numeral.
        sp.setLocale(QLocale.c())
        sp.setRange(lo, hi)
        sp.setValue(value)
        return sp

    @staticmethod
    def _caption(text: str) -> QLabel:
        lab = QLabel(text)
        themed(lab, f"color:{MUTED}; font-size:13px;")
        return lab

    def _build_key_tab(self) -> KeyTab:
        tab = KeyTab()
        tab.keyPicked.connect(self._on_key_tab_picked)
        tab.customChanged.connect(self._on_custom_changed)
        tab.autoToggled.connect(self._on_auto_toggled)
        tab.listenAgain.connect(self._on_listen_again)
        tab.suggestionApplied.connect(self._apply_suggestion)
        scroll = QScrollArea()
        scroll.setWidget(tab)
        scroll.setWidgetResizable(True)
        make_scroll_transparent(scroll)
        self.key_tab_scroll = scroll
        return tab

    def _build_chords_tab(self) -> ChordsTab:
        tab = ChordsTab()
        tab.chordsToggled.connect(self._on_chords_toggled)
        tab.channelChanged.connect(self._on_chord_channel_changed)
        tab.bendToggled.connect(self._on_chord_bend_toggled)
        tab.presetChanged.connect(self._on_chord_preset_changed)
        tab.overrideChosen.connect(self._on_chord_chosen)
        tab.rowReset.connect(self._on_chord_row_reset)
        tab.allReset.connect(self._on_chord_reset_all)
        tab.voicingChanged.connect(self._on_chord_voicing_changed)
        tab.suggestRequested.connect(self._on_chord_suggest)
        tab.suggestionApplied.connect(self._on_chord_suggestion_applied)
        scroll = QScrollArea()
        scroll.setWidget(tab)
        scroll.setWidgetResizable(True)
        make_scroll_transparent(scroll)
        self.chords_scroll = scroll
        return tab

    def _build_assign_tab(self) -> AssignTab:
        tab = AssignTab(BEND_MODES_UI)
        self.assign_melody_spin = tab.melody_spin
        self.assign_trig_spin = tab.trigger_spin
        for sp in (tab.melody_spin, tab.trigger_spin, tab.chord_spin, tab.bend_range_spin):
            sp.setLocale(QLocale.c())
        tab.melody_spin.valueChanged.connect(self._on_assign_channel_changed)
        tab.trigger_spin.valueChanged.connect(self._on_assign_trigger_channel_changed)
        tab.chord_spin.valueChanged.connect(self._on_assign_chord_channel_changed)
        tab.bend_check.toggled.connect(lambda *_: self._on_assign_bend_changed())
        tab.bend_mode_combo.currentIndexChanged.connect(lambda *_: self._on_assign_bend_changed())
        tab.bend_range_spin.valueChanged.connect(lambda *_: self._on_assign_bend_changed())
        for name, card in tab.cards.items():
            card.fieldChanged.connect(self._on_tracker_field)
            card.learnClicked.connect(self._on_learn_clicked)
            card.calibrateClicked.connect(self._on_calibrate_clicked)
            card.resetClicked.connect(self._on_reset_vowel)
        scroll = QScrollArea()
        scroll.setWidget(tab)
        scroll.setWidgetResizable(True)
        make_scroll_transparent(scroll)
        self.assign_scroll = scroll
        return tab

    # -- the status bar --------------------------------------------------------------

    def _build_status_bar(self) -> None:
        sb = self.statusBar()
        sb.setSizeGripEnabled(False)
        sb.setContentsMargins(16, 0, 16, 0)
        # the stats line: faint, clipped on the right, the full text in the tooltip
        self.stats_label = ElidedLabel("", token="faint", px=12)
        sb.addWidget(self.stats_label, 1)
        self.error_label = ElidedLabel("", token="bad", px=12, max_width=360)
        sb.addWidget(self.error_label)
        for w in self._build_sound_controls():
            sb.addPermanentWidget(w)
        sb.addPermanentWidget(self._vsep())
        sb.addPermanentWidget(self._build_rec_light())
        self.midi_light = ActivityLight("MIDI out", role="secondary")
        self.midi_light.setToolTip("Lit while a MIDI port is open; it blinks each time a note leaves the app.")
        sb.addPermanentWidget(self.midi_light)
        self.cpu_label = ElidedLabel("CPU -", token="faint", px=12, max_width=70)
        self.cpu_label.setToolTip("CPU use of the whole VoxMIDI process (one core = 100 %).")
        sb.addPermanentWidget(self.cpu_label)
        self.ui_label = ElidedLabel("UI -", token="faint", px=12, max_width=90)
        self.ui_label.setToolTip("How long the interface needs for one frame (median). The budget is 8 ms.")
        sb.addPermanentWidget(self.ui_label)
        edge = QWidget()             # QStatusBar ignores its right content margin: keep the last label off the edge
        edge.setFixedWidth(14)
        sb.addPermanentWidget(edge)

    # -- device / port lists --------------------------------------------------

    def _load_devices(self) -> None:
        try:
            self._inputs = list(self._list_inputs())
            default = self._default_input()
        except Exception as exc:
            log.exception("could not list input devices")
            self._inputs, default = [], None
            self.show_error(f"cannot list audio devices: {exc}")
        self.input_combo.blockSignals(True)
        self.input_combo.clear()
        for d in self._inputs:
            self.input_combo.addItem(" ".join(d.label.split()), d.index)  # some drivers put newlines in names
        if default is not None:
            i = self.input_combo.findData(default.index)
            if i >= 0:
                self.input_combo.setCurrentIndex(i)
        self.input_combo.blockSignals(False)
        self._apply_device_to_config()
        self._refresh_device_chip()

    def _apply_device_to_config(self) -> None:
        data = self.input_combo.currentData()
        self.engine.config.device = int(data) if data is not None else None
        self.engine.config.exclusive = sys.platform != "darwin" and self.exclusive_check.isChecked()

    def _refresh_ports(self, initial: bool = False) -> None:
        """Re-query MIDI ports. Keeps the current selection if it still exists,
        otherwise picks the loopMIDI/VoxMIDI port when one appeared."""
        try:
            names = list(self._list_ports())
            virtual = self._find_virtual_port()
        except Exception as exc:
            log.exception("could not list MIDI ports")
            names, virtual = [], None
            self.show_error(f"cannot list MIDI ports: {exc}")
        current = self.port_combo.currentData() if self.port_combo.count() else None
        self.port_combo.blockSignals(True)
        self.port_combo.clear()
        self.port_combo.addItem(NO_PORT, None)
        for n in names:
            self.port_combo.addItem(n, n)
        want = current if current in names else virtual
        i = self.port_combo.findData(want) if want else 0
        self.port_combo.setCurrentIndex(max(0, i))
        self.port_combo.blockSignals(False)
        if not initial:
            self._on_port_changed()
        self._update_banner()

    def _update_banner(self) -> None:
        self.banner.setVisible(self.port_combo.currentData() is None)

    # -- settings -------------------------------------------------------------

    @staticmethod
    def _parse_custom(text: str) -> tuple | None:
        """'101010110101' -> 12 bools, or None when it is not 12 bits with at least one note on."""
        t = str(text or "").strip()
        if len(t) != 12 or set(t) - {"0", "1"} or "1" not in t:
            return None
        return tuple(c == "1" for c in t)

    @staticmethod
    def _parse_int_set(text: str, lo: int, hi: int) -> frozenset:
        out = set()
        for part in str(text or "").split(","):
            part = part.strip()
            if part.lstrip("-").isdigit() and lo <= int(part) <= hi:
                out.add(int(part))
        return frozenset(out)

    def _restore_settings(self) -> None:
        s = self.settings
        try:
            version = int(s.value("settings_version", 0, type=int))
            if version < SETTINGS_VERSION:
                # v1 stored the old WASAPI default; drop it once so the new (lower latency) default applies.
                s.remove("input_device")
                s.setValue("settings_version", SETTINGS_VERSION)
                s.sync()
            dev = s.value("input_device", "", type=str)
            if dev:
                i = self.input_combo.findText(dev)
                if i >= 0:
                    self.input_combo.blockSignals(True)
                    self.input_combo.setCurrentIndex(i)
                    self.input_combo.blockSignals(False)
            self.exclusive_check.blockSignals(True)
            self.exclusive_check.setChecked(s.value("exclusive", False, type=bool))
            self.exclusive_check.blockSignals(False)
            port = s.value("midi_port", "", type=str)
            if port:
                i = self.port_combo.findData(port)
                if i >= 0:
                    self.port_combo.blockSignals(True)
                    self.port_combo.setCurrentIndex(i)
                    self.port_combo.blockSignals(False)
            self.gate_slider.blockSignals(True)
            self.gate_slider.setValue(int(s.value("gate_db", GATE_DEFAULT_DB, type=int)))
            self.gate_slider.blockSignals(False)
            self.meter.set_gate(self.gate_slider.value())
            self.root_combo.blockSignals(True)
            self.root_combo.setCurrentIndex(max(0, min(11, int(s.value("key_root", 0, type=int)))))
            self.root_combo.blockSignals(False)
            scale_name = s.value("key_scale", "Chromatic", type=str)
            custom = self._parse_custom(s.value("key_custom", "", type=str))
            if scale_name == CUSTOM and custom is not None:
                self._key_now = (0, CUSTOM, custom)   # the Play combos cannot show Custom: they keep their values
            else:
                sc = self.scale_combo.findText(scale_name)
                self.scale_combo.blockSignals(True)
                self.scale_combo.setCurrentIndex(max(0, sc))
                self.scale_combo.blockSignals(False)
                self._key_now = (self.root_combo.currentIndex(), self.scale_combo.currentText(), None)
            self.channel_spin.blockSignals(True)
            self.channel_spin.setValue(max(1, min(16, int(s.value("channel", 1, type=int)))))
            self.channel_spin.blockSignals(False)

            # performance settings
            self._set_quiet(self.pitch_check.setChecked, s.value("pitch_enabled", True, type=bool), self.pitch_check)
            self._set_quiet(self.octave_spin.setValue, max(-3, min(3, int(s.value("octave", 0, type=int)))),
                            self.octave_spin)
            st = max(0, min(100, int(s.value("stickiness", STICKINESS_DEFAULT, type=int))))
            self._set_quiet(self.stickiness_slider.setValue, st, self.stickiness_slider)
            self._set_quiet(self.bend_check.setChecked, s.value("bend_enabled", True, type=bool), self.bend_check)
            mi = self.bend_mode_combo.findData(s.value("bend_mode", "intellibend", type=str))
            self._set_quiet(self.bend_mode_combo.setCurrentIndex, max(0, mi), self.bend_mode_combo)
            self._set_quiet(self.bend_range_spin.setValue,
                            max(1, min(12, int(s.value("bend_range", BEND_RANGE_DEFAULT, type=int)))),
                            self.bend_range_spin)
            self._set_quiet(self.auto_check.setChecked, s.value("auto_key", True, type=bool), self.auto_check)
            self._set_quiet(self.triggers_check.setChecked, s.value("triggers_enabled", True, type=bool),
                            self.triggers_check)
            self._set_quiet(self.trig_channel_spin.setValue,
                            max(1, min(16, int(s.value("trigger_channel", TRIG_CHANNEL_DEFAULT, type=int)))),
                            self.trig_channel_spin)
            w0 = int(round(self.engine.snapshot().trigger_window_ms))  # a loaded file may carry its own
            w = int(s.value("trigger_window_ms", w0, type=int))
            w = max(TRIG_WINDOW_MIN_MS, min(TRIG_WINDOW_MAX_MS, w))
            self._set_quiet(self.trig_window_slider.setValue, w, self.trig_window_slider)
            self._muted_pcs = self._parse_int_set(s.value("muted_pcs", "", type=str), 0, 11)
            self._muted_notes = self._parse_int_set(s.value("muted_notes", "", type=str), 0, 127)
            self._restore_workspace_settings(s)
        except Exception:
            log.exception("could not restore settings")

    @staticmethod
    def _set_quiet(setter, value, widget) -> None:
        """Set a widget's value without firing its change signal."""
        widget.blockSignals(True)
        try:
            setter(value)
        finally:
            widget.blockSignals(False)

    def _save_settings(self) -> None:
        if self._restoring:
            return
        try:
            s = self.settings
            s.setValue("settings_version", SETTINGS_VERSION)
            s.setValue("input_device", self.input_combo.currentText())
            s.setValue("exclusive", self.exclusive_check.isChecked())
            s.setValue("midi_port", self.port_combo.currentData() or "")
            s.setValue("gate_db", self.gate_slider.value())
            root, scale, custom = self._key_now
            s.setValue("key_root", int(root))
            s.setValue("key_scale", scale)
            s.setValue("key_custom", "".join("1" if c else "0" for c in custom) if scale == CUSTOM and custom else "")
            s.setValue("channel", self.channel_spin.value())
            s.setValue("pitch_enabled", self.pitch_check.isChecked())
            s.setValue("octave", self.octave_spin.value())
            s.setValue("stickiness", self.stickiness_slider.value())
            s.setValue("bend_enabled", self.bend_check.isChecked())
            s.setValue("bend_mode", self.bend_mode_combo.currentData())
            s.setValue("bend_range", self.bend_range_spin.value())
            s.setValue("auto_key", self.auto_check.isChecked())
            s.setValue("triggers_enabled", self.triggers_check.isChecked())
            s.setValue("trigger_channel", self.trig_channel_spin.value())
            s.setValue("trigger_window_ms", self.trig_window_slider.value())
            s.setValue("muted_pcs", ",".join(str(p) for p in sorted(self._muted_pcs)))
            s.setValue("muted_notes", ",".join(str(n) for n in sorted(self._muted_notes)))
            self._write_tracker_settings(s)
            self._write_chord_settings(s)
            self._write_workspace_settings(s)
            s.sync()
        except Exception:
            log.exception("could not save settings")
        if self._current_profile:
            self._refresh_save_button()

    def _apply_all_to_engine(self) -> None:
        self._apply_device_to_config()
        port = self.port_combo.currentData()
        if port:
            self.engine.set_midi_port(port)
        self.engine.set_gate_db(float(self.gate_slider.value()))
        self.engine.set_melody_channel(self.channel_spin.value() - 1)
        self.engine.set_pitch_enabled(self.pitch_check.isChecked())
        self.engine.set_octave(self.octave_spin.value())
        self.engine.set_stickiness(self.stickiness_slider.value() / 100.0)
        self._push_bend()
        self._sync_bend_enabled()
        self.engine.set_triggers_enabled(self.triggers_check.isChecked())
        self.pad_host.setEnabled(self.triggers_check.isChecked())
        self.engine.set_trigger_channel(self.trig_channel_spin.value() - 1)
        if abs(self.engine.snapshot().trigger_window_ms - self.trig_window_slider.value()) > 1e-6:
            self.engine.set_trigger_window_ms(float(self.trig_window_slider.value()))
        self.wheel.set_muted(self._muted_pcs)
        self.piano.set_muted(self._muted_pcs, self._muted_notes)
        root, scale, custom = self._key_now
        if self.auto_check.isChecked():
            # Auto key: the engine owns the key; the combos/wheel follow it from the state.
            self.engine.set_auto_key(True)
            self.engine.set_mutes(self._muted_pcs, self._muted_notes)
            self._show_key(0, "Chromatic", auto=True, voiced_s=0.0)
        else:
            self.engine.set_key(KeySettings(root, scale, custom, self._muted_pcs, self._muted_notes))  # auto off
            self._show_key(root, scale, auto=False, custom=custom)

    def _push_bend(self) -> None:
        self.engine.set_bend(self.bend_check.isChecked(), self.bend_mode_combo.currentData() or "intellibend",
                             self.bend_range_spin.value())

    def _sync_bend_enabled(self) -> None:
        on = self.bend_check.isChecked()
        self.bend_mode_combo.setEnabled(on)
        self.bend_range_spin.setEnabled(on)
        self.assign_tab.bend_mode_combo.setEnabled(on)
        self.assign_tab.bend_range_spin.setEnabled(on)
        if not on:
            self.wheel.set_bend(0.0)

    # -- key display ----------------------------------------------------------

    @staticmethod
    def _norm_custom(custom) -> tuple | None:
        if custom is None:
            return None
        c = tuple(bool(v) for v in custom)
        return c if len(c) == 12 and any(c) else None

    def _show_key(self, root: int, scale: str, auto: bool, voiced_s: float = 0.0, custom=None) -> None:
        """Draw a key on the wheel, keyboard, labels and Key tab (does not touch the engine)."""
        root = int(root) % 12
        custom = self._norm_custom(custom)
        if scale == CUSTOM and custom is None:   # a Custom key without notes: keep the last notes we knew
            prev = self._key_now[2] if self._key_now[1] == CUSTOM else None
            custom = prev or (True,) * 12
        if scale != CUSTOM:
            custom = None
        self._key_now = (root, scale, custom)
        sig = (root, scale, custom)
        mask = None
        try:
            mask = pitch_class_mask(root, scale, custom)
            if sig != self._shown_key:
                self.wheel.set_key_mask(mask)
                self.piano.set_allowed_mask(mask)
                self._shown_key = sig
        except Exception:
            log.exception("bad key %s %s", root, scale)
        if scale == CUSTOM:
            name = "Custom"
        elif scale == "Chromatic":
            name = "Chromatic"
        else:
            name = f"{NOTE_NAMES[root]} {scale}"
        locked = scale != "Chromatic"
        label = name + (" (auto)" if auto and locked else "")
        self.key_label.setText(label)
        if auto and not locked:
            if voiced_s <= 0.0:
                status = "Auto key: sing a few phrases to detect your key."
            else:
                status = f"listening... {voiced_s:.1f} s"
                if voiced_s >= AUTO_KEY_LOCK_S:
                    status += " (not sure yet)"
        elif auto:
            status = "Following your singing"
        else:
            status = "Fixed key (auto key off)"
        self.key_status.setText(status)
        if mask is not None:
            now = label if scale != CUSTOM else "Custom: " + " ".join(
                NOTE_NAMES[i] for i in range(12) if custom[i])
            self.key_tab.show_key(root, scale, mask, custom, auto, now)
        self._set_quiet(self.auto_check.setChecked, bool(auto), self.auto_check)

    def _sync_play_combos(self, root: int, scale: str) -> None:
        """Make the Play tab's quick picker show a key (it cannot show Custom: it is left alone then)."""
        if scale == CUSTOM:
            return
        self._set_quiet(self.root_combo.setCurrentIndex, int(root) % 12, self.root_combo)
        si = self.scale_combo.findText(scale)
        if si >= 0:
            self._set_quiet(self.scale_combo.setCurrentIndex, si, self.scale_combo)

    def _follow_key(self, st: EngineState) -> None:
        """Make the key UI mirror the key the engine applies now (auto key can change it any time)."""
        root, scale = int(st.key_root) % 12, str(st.key_scale)
        self._sync_play_combos(root, scale)
        self._show_key(root, scale, bool(st.auto_key), float(st.key_voiced_s), custom=st.key_custom)
        self._update_suggestions(tuple(st.key_suggestions or ()))

    def _update_suggestions(self, suggestions: tuple) -> None:
        sig = tuple((s.root, s.scale, int(round(s.score * 100)), int(round(s.confidence * 100)))
                    for s in suggestions[:3])
        if sig == self._sugg_sig:
            return
        self._sugg_sig = sig
        self._suggestions = [(s.root, s.scale) for s in suggestions[:3]]
        self.sugg_caption.setVisible(bool(sig))
        for i, b in enumerate(self.suggestion_buttons):
            if i < len(sig):
                root, scale, fit, conf = sig[i]
                b.setText(f"{NOTE_NAMES[root % 12]} {scale}  {fit}%")
                b.setToolTip(f"Fit {fit}%, confidence {conf}%. Click to use this key.")
                b.show()
            else:
                b.hide()

    # -- slots ----------------------------------------------------------------

    def _hold_key(self) -> None:
        self._key_hold_until = time.monotonic() + USER_ACTION_HOLD_S

    def _user_set_key(self, root: int, scale: str, custom=None) -> None:
        """The user picked a key: it goes to the engine (which turns auto key off) and the UI follows at once."""
        self._hold_key()
        custom = self._norm_custom(custom) if scale == CUSTOM else None
        self._set_quiet(self.auto_check.setChecked, False, self.auto_check)
        self.engine.set_key(KeySettings(root, scale, custom, self._muted_pcs, self._muted_notes))
        self._sync_play_combos(root, scale)
        self._show_key(root, scale, auto=False, custom=custom)
        self._save_settings()

    @guarded
    def _on_key_changed(self, *_) -> None:
        self._user_set_key(self.root_combo.currentIndex(), self.scale_combo.currentText())

    @guarded
    def _on_key_tab_picked(self, root: int, scale: str) -> None:
        if scale == CUSTOM:
            # Start Custom as a copy of the key applied now (D Dorian -> its seven notes).
            r, sc, cu = self._key_now
            if sc == CUSTOM and cu:
                custom = cu
            else:
                custom = tuple(bool(v) for v in pitch_class_mask(r, sc))
            self._user_set_key(0, CUSTOM, custom)
        else:
            self._user_set_key(int(root), scale)

    @guarded
    def _on_custom_changed(self, custom) -> None:
        c = self._norm_custom(custom)
        if c is not None:    # at least one note must stay on
            self._user_set_key(0, CUSTOM, c)

    @guarded
    def _apply_suggestion(self, root: int, scale: str) -> None:
        self._user_set_key(int(root), scale)

    @guarded
    def _on_suggestion_clicked(self, i: int) -> None:
        if not 0 <= i < len(self._suggestions):
            return
        root, scale = self._suggestions[i]
        self._apply_suggestion(root, scale)

    @guarded
    def _on_auto_toggled(self, on: bool) -> None:
        self._hold_key()
        self.engine.set_auto_key(bool(on))
        self._set_quiet(self.auto_check.setChecked, bool(on), self.auto_check)
        r, sc, cu = self._key_now
        self._show_key(r, sc, bool(on), custom=cu)
        self._save_settings()

    @guarded
    def _on_redetect_clicked(self, *_) -> None:
        self._hold_key()
        self.engine.reset_key_detection()
        self.engine.set_auto_key(True)
        self._set_quiet(self.auto_check.setChecked, True, self.auto_check)
        r, sc, cu = self._key_now
        self._show_key(r, sc, True, custom=cu)
        self._save_settings()

    @guarded
    def _on_listen_again(self, *_) -> None:
        """Key tab: clear the histogram and suggestions only. The applied key and auto key stay as they are."""
        self.engine.reset_key_detection()
        self.key_tab.set_detection((0.0,) * 12, 0.0, ())

    def _set_mutes(self, pcs, notes) -> None:
        self._muted_pcs, self._muted_notes = frozenset(pcs), frozenset(notes)
        self._mute_hold_until = time.monotonic() + USER_ACTION_HOLD_S
        self.wheel.set_muted(self._muted_pcs)
        self.piano.set_muted(self._muted_pcs, self._muted_notes)
        self.engine.set_mutes(self._muted_pcs, self._muted_notes)
        self._save_settings()

    @guarded
    def _on_pc_clicked(self, pc: int) -> None:
        self._set_mutes(self._muted_pcs ^ {int(pc)}, self._muted_notes)

    @guarded
    def _on_note_clicked(self, note: int) -> None:
        self._set_mutes(self._muted_pcs, self._muted_notes ^ {int(note)})

    @guarded
    def _on_pitch_toggled(self, on: bool) -> None:
        self.engine.set_pitch_enabled(bool(on))
        self._save_settings()

    @guarded
    def _on_octave_changed(self, value: int) -> None:
        self.engine.set_octave(int(value))
        self._save_settings()

    @guarded
    def _on_stickiness_changed(self, value: int) -> None:
        self.engine.set_stickiness(value / 100.0)
        self._save_settings()

    @guarded
    def _on_bend_changed(self, *_) -> None:
        """A Play-tab bend control changed: mirror it to the Assign tab, then apply."""
        a = self.assign_tab
        self._set_quiet(a.bend_check.setChecked, self.bend_check.isChecked(), a.bend_check)
        self._set_quiet(a.bend_mode_combo.setCurrentIndex, self.bend_mode_combo.currentIndex(), a.bend_mode_combo)
        self._set_quiet(a.bend_range_spin.setValue, self.bend_range_spin.value(), a.bend_range_spin)
        self._sync_bend_enabled()
        self._push_bend()
        self._save_settings()

    @guarded
    def _on_assign_bend_changed(self, *_) -> None:
        """An Assign-tab bend control changed: copy it to the Play tab (the single source), then apply."""
        a = self.assign_tab
        self._set_quiet(self.bend_check.setChecked, a.bend_check.isChecked(), self.bend_check)
        self._set_quiet(self.bend_mode_combo.setCurrentIndex, a.bend_mode_combo.currentIndex(), self.bend_mode_combo)
        self._set_quiet(self.bend_range_spin.setValue, a.bend_range_spin.value(), self.bend_range_spin)
        self._on_bend_changed()

    @guarded
    def _on_device_changed(self, *_) -> None:
        self._refresh_device_chip()
        self._apply_device_to_config()
        self._save_settings()
        self._restart_if_running()

    @guarded
    def _on_exclusive_toggled(self, *_) -> None:
        self._apply_device_to_config()
        self._save_settings()
        self._restart_if_running()

    def _restart_if_running(self) -> None:
        if self.engine.running:
            try:
                self.engine.stop()
            except Exception as exc:
                log.exception("stop failed")
                self.show_error(f"stop failed: {exc}")
            self._start_engine()

    @guarded
    def _on_port_changed(self, *_) -> None:
        self.engine.set_midi_port(self.port_combo.currentData())
        self._refresh_device_chip()
        self._update_banner()
        self._save_settings()

    @guarded
    def _on_refresh_clicked(self, *_) -> None:
        self._refresh_ports()

    @guarded
    def _on_run_clicked(self, *_) -> None:
        if self.engine.running:
            try:
                self.engine.stop()
            except Exception as exc:
                log.exception("stop failed")
                self.show_error(f"stop failed: {exc}")
        else:
            self._start_engine()
        self._sync_run_button()

    def _start_engine(self) -> None:
        self._apply_device_to_config()
        try:
            self.engine.start()
        except Exception as exc:
            log.exception("engine start failed")
            try:
                self.engine.stop()  # drop any half-built stream/thread
            except Exception:
                pass
            self.show_error(f"cannot start audio: {exc}")
        self._sync_run_button()

    def _show_run_state(self, running: bool) -> None:
        """Start/Stop button, status dot + text and the Start-button ring follow the engine (only on a change)."""
        label = "Stop" if running else "Start"
        if self.run_btn.text() != label:
            self.run_btn.setText(label)
            self.run_btn.updateGeometry()
        self.run_btn.set_running(running)
        self.top_bar.set_live(running)
        self.status_dot.set_live(running)
        text = "Listening" if running else "Stopped"
        if self.status_text.text() != text:
            self.status_text.setText(text)

    def _sync_run_button(self) -> None:
        self._show_run_state(bool(self.engine.running))
        self._refresh_trigger_ui()
        self._sync_expression(self.engine.snapshot())
        self._sync_capture(self.engine.snapshot())      # Stop while recording: the finished take shows up now

    @guarded
    def _on_panic_clicked(self, *_) -> None:
        self.engine.panic()

    @guarded
    def _on_gate_changed(self, value: int) -> None:
        self.meter.set_gate(value)
        self.engine.set_gate_db(float(value))
        self._save_settings()

    @guarded
    def _on_meter_gate(self, db: float) -> None:
        """The gate tick on the level meter was dragged: the Gate knob (and so the engine) follows."""
        self.gate_slider.setValue(int(round(db)))

    @guarded
    def _on_gain_knob(self, value: int) -> None:
        self.apply_input_gain(value / 2.0)

    @guarded
    def _on_chord_preset_combo(self, *_) -> None:
        """The Play tab's chord-preset combo drives the Chords tab's (which owns the engine call)."""
        i = self.chords_tab.preset_combo.findText(self.chord_preset_combo.currentText())
        if i >= 0 and i != self.chords_tab.preset_combo.currentIndex():
            self.chords_tab.preset_combo.setCurrentIndex(i)

    @guarded
    def _on_channel_changed(self, value: int) -> None:
        self._set_quiet(self.assign_melody_spin.setValue, int(value), self.assign_melody_spin)
        self.engine.set_melody_channel(value - 1)
        self._save_settings()

    @guarded
    def _on_assign_channel_changed(self, value: int) -> None:
        self._set_quiet(self.channel_spin.setValue, int(value), self.channel_spin)
        self._on_channel_changed(int(value))

    # -- expression trackers ---------------------------------------

    def _mirror_to_assign(self) -> None:
        """Copy the Play/Train controls (the single source) onto their Assign-tab mirrors."""
        a = self.assign_tab
        self._set_quiet(a.melody_spin.setValue, self.channel_spin.value(), a.melody_spin)
        self._set_quiet(a.trigger_spin.setValue, self.trig_channel_spin.value(), a.trigger_spin)
        self._set_quiet(a.bend_check.setChecked, self.bend_check.isChecked(), a.bend_check)
        self._set_quiet(a.bend_mode_combo.setCurrentIndex, self.bend_mode_combo.currentIndex(), a.bend_mode_combo)
        self._set_quiet(a.bend_range_spin.setValue, self.bend_range_spin.value(), a.bend_range_spin)
        a.bend_mode_combo.setEnabled(self.bend_check.isChecked())
        a.bend_range_spin.setEnabled(self.bend_check.isChecked())

    def _tracker_json(self) -> str:
        return json.dumps(self.engine.tracker_settings(), separators=(",", ":"))

    def _write_tracker_settings(self, s: QSettings) -> None:
        try:
            s.setValue("tracker_settings", self._tracker_json())
        except Exception:
            log.exception("could not save tracker settings")

    def _restore_trackers(self) -> None:
        """Load the saved tracker settings into the engine; bad data is ignored (defaults stay)."""
        try:
            raw = self.settings.value("tracker_settings", "", type=str)
            if isinstance(raw, (list, tuple)):    # an INI value with commas can come back split
                raw = ",".join(str(x) for x in raw)
            if raw:
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise ValueError("not a settings object")
                self.engine.load_tracker_settings(data)
        except Exception as exc:
            log.exception("could not restore tracker settings")
            self._reset_trackers_to_default()
            self.show_error(f"saved tracker settings ignored: {exc}")
        self._sync_tracker_widgets()

    def _reset_trackers_to_default(self) -> None:
        try:
            for name in TRACKERS:
                self.engine.set_tracker(name, **vars(DEFAULT_CONFIGS[name]))
            for v in ("aaa", "ooo", "eee"):
                self.engine.reset_vowel(v)
        except Exception:
            log.exception("could not reset trackers")

    def _sync_tracker_widgets(self) -> None:
        """Show the engine's tracker configs on the Assign cards and the Play meters."""
        for name in TRACKERS:
            cfg = self.engine.tracker_configs[name]
            self.assign_tab.cards[name].sync_from_config(cfg)
            m = self.tracker_meters[name]
            m.set_enabled(cfg.enabled)
            m.set_cc(cfg.cc, cfg.channel)

    @guarded
    def _on_meter_edit(self, name: str) -> None:
        """Right-click on an expression meter -> "Edit in Assign tab": show that tab, scrolled to the tracker's card."""
        self._pending_card = name
        self.tabs.setCurrentWidget(self.assign_scroll)
        QTimer.singleShot(0, self._scroll_assign_card)

    @guarded
    def _scroll_assign_card(self) -> None:
        name = getattr(self, "_pending_card", None)
        card = self.assign_tab.cards.get(name) if name else None
        if card is None:
            return
        self.assign_scroll.ensureWidgetVisible(card, 0, 40)
        card.flash()
        self._pending_card = None

    @guarded
    def _on_meter_clicked(self, name: str) -> None:
        check = self.assign_tab.cards[name].enabled_check
        check.setChecked(not check.isChecked())   # fires the same path as the Assign checkbox

    @guarded
    def _on_tracker_field(self, name: str, field: str, value) -> None:
        self.engine.set_tracker(name, **{field: value})
        m = self.tracker_meters[name]
        if field == "enabled":
            m.set_enabled(bool(value))
        elif field in ("cc", "channel"):
            cfg = self.engine.tracker_configs[name]
            m.set_cc(cfg.cc, cfg.channel)
        self._save_settings()

    @guarded
    def _on_learn_clicked(self, name: str) -> None:
        try:
            self.engine.midi_learn(name)
        except Exception as exc:
            log.exception("midi learn failed")
            self.show_error(f"MIDI learn failed: {exc}")
            return
        if self.port_combo.currentData() is None:
            self.show_error("No MIDI port is selected, so nothing is being sent")

    @guarded
    def _on_calibrate_clicked(self, vowel: str) -> None:
        try:
            self.engine.calibrate_vowel(vowel)
        except Exception as exc:
            self.show_error(str(exc))

    @guarded
    def _on_reset_vowel(self, vowel: str) -> None:
        self.engine.reset_vowel(vowel)
        self._save_settings()

    def _sync_expression(self, st: EngineState) -> None:
        """Meters, Assign-tab live bars, calibration and learn state from the engine snapshot."""
        levels = tuple(st.tracker_levels or ())
        running = self._engine_running()
        calibrating = st.calibrating
        learn = st.midi_learn
        calibrated = tuple(st.vowels_calibrated or ())
        for i, name in enumerate(TRACKERS):
            lv = float(levels[i]) if i < len(levels) else 0.0
            m = self.tracker_meters[name]
            m.set_level(lv)
            self.assign_tab.cards[name].set_live(lv, m.enabled, running, learn == name, learn is not None,
                                                 calibrating, name in calibrated)
        self.assign_tab.set_message(str(st.calibration_message or ""), calibrating)
        self.assign_tab.set_formants(st.formants)
        if calibrated != self._vowels_cal_prev:
            if self._vowels_cal_prev is not None:
                self._save_settings()    # a calibration finished or was reset: keep it
            self._vowels_cal_prev = calibrated

    # -- chords -----------------------------------------------------

    def _chord_json(self) -> str:
        return json.dumps(self.engine.chord_settings(), separators=(",", ":"))

    def _write_chord_settings(self, s: QSettings) -> None:
        try:
            s.setValue("chord_settings", self._chord_json())
        except Exception:
            log.exception("could not save chord settings")

    def _restore_chords(self) -> None:
        """Load the saved chord settings into the engine (bad data -> defaults + a status message), then show them."""
        try:
            raw = self.settings.value("chord_settings", "", type=str)
            if isinstance(raw, (list, tuple)):    # an INI value with commas can come back split
                raw = ",".join(str(x) for x in raw)
            if raw:
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise ValueError("not a settings object")
                self.engine.load_chord_settings(data)
        except Exception as exc:
            log.exception("could not restore chord settings")
            self.show_error(f"saved chord settings ignored: {exc}")
        try:
            # The engine's chord state is only filled in by a chord edit: re-send the preset to fill it now.
            self.engine.set_chord_preset(self.engine.snapshot().chord_preset)
        except Exception:
            log.exception("could not refresh chord state")
        self._sync_chords(self.engine.snapshot(), force=True)

    def _hold_chords(self) -> None:
        self._chords_hold_until = time.monotonic() + USER_ACTION_HOLD_S

    def _after_chord_action(self) -> None:
        """A chord control changed: show the engine's answer (at once when stopped), keep it, and save."""
        self._hold_chords()
        if not self._engine_running():
            self._sync_chords(self.engine.snapshot(), force=True)
        self._save_settings()
        if self._engine_running() and not self._restoring:
            self.chord_save_timer.start()   # the running engine applies the edit a moment later: save that too

    def _sync_chords(self, st: EngineState, force: bool = False) -> None:
        """Chords tab and Play-tab chord widgets from the engine snapshot."""
        tab = self.chords_tab
        tab.set_table((int(st.key_root) % 12, str(st.key_scale), self._norm_custom(st.key_custom)),
                      st.chord_table, tuple(st.chord_overrides or ()))
        if force or time.monotonic() >= self._chords_hold_until:
            tab.set_controls(st.chords_enabled, st.chord_channel, st.chord_bend, st.chord_preset)
            self._set_quiet(self.chords_check.setChecked, bool(st.chords_enabled), self.chords_check)
            self._set_quiet(self.chord_bend_check.setChecked, bool(st.chord_bend), self.chord_bend_check)
            self._set_quiet(self.assign_tab.chord_spin.setValue, int(st.chord_channel) + 1,
                            self.assign_tab.chord_spin)
            if st.chord_voicing is not None:
                tab.set_voicing(st.chord_voicing)
        i = self.chord_preset_combo.findText(str(st.chord_preset))
        if i >= 0 and i != self.chord_preset_combo.currentIndex():
            self._set_quiet(self.chord_preset_combo.setCurrentIndex, i, self.chord_preset_combo)
        sung = int(st.note) % 12 if st.note is not None else None
        name = st.current_chord
        tab.set_live(name, st.current_chord_notes, sung)
        notes = tuple(st.current_chord_notes or ()) if (st.chords_enabled and name) else ()
        self.wheel.set_chord_pcs({int(n) % 12 for n in notes})
        self.piano.set_chord_notes(notes)
        if st.chords_enabled and name:
            text = f"{name}    {chord_notes_text(st.current_chord_notes)}"
        elif st.chords_enabled:
            text = "Chords on"
        else:
            text = ""
        if text != self.chord_label.text():
            self.chord_label.setText(text)

    @guarded
    def _on_chords_toggled(self, on: bool) -> None:
        self._set_quiet(self.chords_check.setChecked, bool(on), self.chords_check)
        self._set_quiet(self.chords_tab.chords_check.setChecked, bool(on), self.chords_tab.chords_check)
        self.engine.set_chords_enabled(bool(on))
        if not on:
            self.chord_label.setText("")
        self._after_chord_action()

    @guarded
    def _on_chord_bend_toggled(self, on: bool) -> None:
        self._set_quiet(self.chord_bend_check.setChecked, bool(on), self.chord_bend_check)
        self._set_quiet(self.chords_tab.bend_check.setChecked, bool(on), self.chords_tab.bend_check)
        self.engine.set_chord_bend(bool(on))
        self._after_chord_action()

    @guarded
    def _on_chord_channel_changed(self, value: int) -> None:
        self._set_quiet(self.assign_tab.chord_spin.setValue, int(value), self.assign_tab.chord_spin)
        self.engine.set_chord_channel(int(value) - 1)
        self._after_chord_action()

    @guarded
    def _on_assign_chord_channel_changed(self, value: int) -> None:
        self._set_quiet(self.chords_tab.channel_spin.setValue, int(value), self.chords_tab.channel_spin)
        self._on_chord_channel_changed(int(value))

    @guarded
    def _on_chord_preset_changed(self, name: str) -> None:
        try:
            self.engine.set_chord_preset(name)
        except ValueError as exc:
            self.show_error(str(exc))
            return
        self._after_chord_action()

    @guarded
    def _on_chord_chosen(self, pc: int, text: str) -> None:
        row = self.chords_tab.rows.get(int(pc))
        try:
            self.engine.set_chord_override(int(pc), None if text == NO_CHORD else text)
        except ValueError as exc:       # the row already checks, but never send a bad name on
            if row is not None:
                row.set_invalid(True, f"Not a chord: {exc}")
            return
        self._after_chord_action()

    @guarded
    def _on_chord_row_reset(self, pc: int) -> None:
        self.engine.clear_chord_override(int(pc))
        self._after_chord_action()

    @guarded
    def _on_chord_reset_all(self, *_) -> None:
        self.engine.clear_chord_override()
        self._after_chord_action()

    @guarded
    def _on_chord_voicing_changed(self, values: dict) -> None:
        try:
            self.engine.set_chord_voicing(**values)
        except (ValueError, TypeError) as exc:
            self.show_error(str(exc))
            return
        self._after_chord_action()

    @guarded
    def _on_chord_suggest(self, *_) -> None:
        proposal = self.engine.suggest_chords_for_melody()
        if not proposal:
            self._chord_proposal = {}
            self.chords_tab.show_hint(SUGGEST_HINT)
            return
        self._chord_proposal = dict(proposal)
        pairs = [(NOTE_NAMES[int(pc) % 12], c if isinstance(c, str) else c.name())
                 for pc, c in sorted(self._chord_proposal.items())]
        self.chords_tab.show_proposal(pairs)

    @guarded
    def _on_chord_suggestion_applied(self, *_) -> None:
        proposal, self._chord_proposal = self._chord_proposal, {}
        self.chords_tab.hide_proposal()
        if proposal:
            self.engine.apply_chord_suggestion(proposal)
            self._after_chord_action()

    # -- triggers -------------------------------------------------------------

    def _engine_running(self) -> bool:
        return bool(self.engine.running)

    def _confirm(self, title: str, text: str) -> bool:
        box = QMessageBox(QMessageBox.Icon.Question, title, text,
                          QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, self)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        return box.exec() == QMessageBox.StandardButton.Yes

    def _load_triggers(self) -> None:
        try:
            self.engine.load_triggers(self._trigger_path)  # False = no file yet, which is fine
        except Exception as exc:
            log.exception("could not load triggers")
            self._triggers_ok = False
            self.show_error(f"cannot load triggers: {exc}")

    def _save_triggers(self) -> None:
        try:
            self.engine.save_triggers(self._trigger_path)
        except Exception as exc:
            log.exception("could not save triggers")
            self.show_error(f"cannot save triggers: {exc}")

    def _refresh_trigger_ui(self) -> None:
        self._sync_triggers(self.engine.snapshot())

    def _after_trigger_edit(self) -> None:
        self._triggers_ok = True  # the user chose to overwrite whatever could not be loaded
        self._save_triggers()
        self._refresh_trigger_ui()

    def _sync_triggers(self, st: EngineState) -> None:
        """Mirror the engine's trigger list onto the Train cards and the Play pads."""
        infos = tuple(st.triggers or ())
        tid = st.training_id
        if self._prev_training_id is not None and tid is None:
            self._save_triggers()  # a recording run just ended (12 takes, stopped, or trigger removed)
        self._prev_training_id = tid
        running = self._engine_running()
        warnings = tuple(st.trigger_warnings or ())
        sig = (infos, tid, int(st.training_takes) if tid is not None else 0, warnings, running,
               int(st.trigger_hits), int(st.trigger_rejected))
        if sig == self._trig_sig:
            return
        self._trig_sig = sig

        ids = tuple(i.id for i in infos)
        if ids != self._card_ids:
            self._rebuild_cards(infos)
        for i in infos:
            card = self._cards.get(i.id)
            if card is not None:
                card.update_info(i, tid == i.id, int(st.training_takes), running)
        if ids != self._pad_ids:
            self._rebuild_pads(infos)
        for i in infos:
            pad = self._pads.get(i.id)
            if pad is not None:
                pad.set_info(i)

        full = len(infos) >= MAX_TRIGGERS
        for b in (self.add_btn, self.play_add_btn, self.add_slot):
            b.setEnabled(not full)
        tip = f"Maximum of {MAX_TRIGGERS} triggers reached." if full else None
        self.add_btn.setToolTip(tip or "Add a trigger (up to 8). If the audio is running it starts recording at once.")
        self.play_add_btn.setToolTip(tip or "Add a sound (a trigger) and go to the Train tab to record it.")
        self.add_slot.setVisible(not full)
        self.train_empty_label.setVisible(not infos)
        self.pad_empty_label.setVisible(not infos)
        self._show_warnings(infos, warnings)
        self.trig_stats_label.setText(f"hits {st.trigger_hits}   unmatched {st.trigger_rejected}")

    def _show_warnings(self, infos: tuple, warnings: tuple) -> None:
        names = {i.id: i.name for i in infos}
        lines = []
        for a, b, rate in warnings:
            if a in names and b in names:
                lines.append(f"'{html.escape(names[a], quote=False)}' and '{html.escape(names[b], quote=False)}' "
                             f"sound too alike ({round(float(rate) * 100)}% mixed up) - retrain one with a "
                             f"more different sound.")
        self.warn_label.setText("<br>".join(lines))
        self.warn_label.setVisible(bool(lines))

    def _rebuild_cards(self, infos: tuple) -> None:
        for c in self._cards.values():
            self.cards_layout.removeWidget(c)
            c.setParent(None)
            c.deleteLater()
        self._cards = {}
        for n, info in enumerate(infos):
            card = TriggerCard(info.id, n)
            card.nameCommitted.connect(self._on_card_name)
            card.noteChanged.connect(self._on_card_note)
            card.velocityChanged.connect(self._on_card_velocity)
            card.outputChanged.connect(self._on_card_output)
            card.sampleChanged.connect(self._on_card_sample)
            card.recordClicked.connect(self._on_card_record)
            card.clearClicked.connect(self._on_card_clear)
            card.deleteClicked.connect(self._on_card_delete)
            self.cards_layout.insertWidget(1 + n, card)  # index 0 is the empty-state label
            self._cards[info.id] = card
        self._card_ids = tuple(i.id for i in infos)

    def _rebuild_pads(self, infos: tuple) -> None:
        for p in self._pads.values():
            self.pad_grid.removeWidget(p)
            p.setParent(None)
            p.deleteLater()
        self._pads = {}
        self.pad_grid.removeWidget(self.add_slot)
        for n, info in enumerate(infos):
            pad = TriggerPad(info, n)
            self.pad_grid.addWidget(pad, n // 2, n % 2)
            self._pads[info.id] = pad
        n = len(infos)
        if n < MAX_TRIGGERS:                      # the dashed "+" slot takes the first empty place
            self.pad_grid.addWidget(self.add_slot, n // 2, n % 2)
        self._pad_ids = tuple(i.id for i in infos)

    @guarded
    def _add_trigger(self, jump: bool = False) -> None:
        tid = self.engine.add_trigger()
        if tid is None:
            self.show_error(f"Maximum of {MAX_TRIGGERS} triggers reached")
            return
        self._after_trigger_edit()
        if jump:
            self.tabs.setCurrentWidget(self.train_tab)
        if self._engine_running():
            self._begin_recording(tid)

    def _begin_recording(self, tid: int) -> None:
        self.engine.start_training(tid)
        self._refresh_trigger_ui()

    @guarded
    def _on_card_name(self, tid: int, name: str) -> None:
        self.engine.set_trigger(tid, name=name)
        self._after_trigger_edit()

    @guarded
    def _on_card_note(self, tid: int, note: int) -> None:
        self.engine.set_trigger(tid, note=note)
        self._after_trigger_edit()

    @guarded
    def _on_card_velocity(self, tid: int, mode: str) -> None:
        self.engine.set_trigger(tid, velocity_mode=mode)
        self._after_trigger_edit()

    @guarded
    def _on_card_output(self, tid: int, output: str) -> None:
        self.engine.set_trigger(tid, output=output)
        self._after_trigger_edit()

    @guarded
    def _on_card_sample(self, tid: int, sample) -> None:
        self.engine.set_trigger(tid, sample=sample)
        self._after_trigger_edit()

    @guarded
    def _on_card_record(self, tid: int) -> None:
        if self.engine.snapshot().training_id == tid:
            self.engine.stop_training()
            self._prev_training_id = None  # saved right here, not again by the transition check
            self._after_trigger_edit()
        elif self._engine_running():
            self._begin_recording(tid)
        else:
            self.show_error("Press Start first, then Record")

    def _trigger_name(self, tid: int) -> str:
        info = next((i for i in self.engine.snapshot().triggers if i.id == tid), None)
        return info.name if info else f"trigger {tid}"

    @guarded
    def _on_card_clear(self, tid: int) -> None:
        if self._confirm("Clear takes", f"Delete all recorded takes of '{self._trigger_name(tid)}'?"):
            self.engine.clear_trigger(tid)
            self._after_trigger_edit()

    @guarded
    def _on_card_delete(self, tid: int) -> None:
        if self._confirm("Delete trigger", f"Delete the trigger '{self._trigger_name(tid)}'?"):
            self.engine.remove_trigger(tid)
            self._after_trigger_edit()

    @guarded
    def _on_triggers_toggled(self, on: bool) -> None:
        self.engine.set_triggers_enabled(bool(on))
        self.pad_host.setEnabled(bool(on))
        self._save_settings()

    @guarded
    def _on_trigger_channel_changed(self, value: int) -> None:
        self._set_quiet(self.assign_trig_spin.setValue, int(value), self.assign_trig_spin)
        self.engine.set_trigger_channel(int(value) - 1)
        self._save_settings()

    @guarded
    def _on_assign_trigger_channel_changed(self, value: int) -> None:
        self._set_quiet(self.trig_channel_spin.setValue, int(value), self.trig_channel_spin)
        self._on_trigger_channel_changed(int(value))

    @guarded
    def _on_window_slider(self, value: int) -> None:
        self.window_timer.start()  # applied once the knob rests
        self._save_settings()

    @guarded
    def _apply_window(self) -> None:
        self.engine.set_trigger_window_ms(float(self.trig_window_slider.value()))
        self._after_trigger_edit()

    # pads

    def _flash_pads(self, st: EngineState) -> None:
        lh = st.last_hit
        if lh is None or lh[2] == self._last_hit_seq:
            return
        self._last_hit_seq = lh[2]
        pad = self._pads.get(lh[0])
        if pad is not None:
            pad.hit(int(lh[1]))
            if self._autostart and not self.pad_timer.isActive():
                self.pad_timer.start()

    @guarded
    def _tick_pads(self, now: float | None = None) -> None:
        now = time.monotonic() if not isinstance(now, float) else now
        active = False
        for pad in self._pads.values():
            active = pad.tick(now) or active
        if not active:
            self.pad_timer.stop()

    # -- polling --------------------------------------------------------------

    @guarded
    def _poll(self) -> None:
        """~30 Hz timer slot: pull the engine snapshot and repaint. Its cost is kept in motion.STATS."""
        t0 = motion.now()
        try:
            self._apply_state(self.engine.snapshot())
        finally:
            motion.STATS.add_poll(motion.now() - t0)

    def _apply_state(self, st: EngineState) -> None:
        self.wheel.set_state(st.note, st.cents, st.f0, st.raw_midi)
        self.piano.set_active(st.note)
        self.wheel.set_bend(st.bend_semitones if (self.bend_check.isChecked() and st.bend_enabled) else 0.0)
        now = time.monotonic()
        if now >= self._key_hold_until:
            self._follow_key(st)
        self.key_tab.set_detection(st.key_histogram, float(st.key_voiced_s), tuple(st.key_suggestions or ()))
        if now >= self._mute_hold_until:
            pcs, notes = frozenset(st.muted_pcs), frozenset(st.muted_notes)
            if (pcs, notes) != (self._muted_pcs, self._muted_notes):
                self._muted_pcs, self._muted_notes = pcs, notes
                self.wheel.set_muted(pcs)
                self.piano.set_muted(pcs, notes)
        self._sync_triggers(st)
        self._flash_pads(st)
        self._sync_expression(st)
        self._sync_chords(st)
        self._sync_notes(st)
        self._sync_capture(st)
        self.meter.set_level(st.level_db, st.gate_open)
        self._show_run_state(bool(self.engine.running))
        self._flash_midi_light(st)

    def _flash_midi_light(self, st: EngineState) -> None:
        """The "MIDI out" light blinks whenever a new note or trigger hit leaves the app (a note on, a pad hit)."""
        if not self.midi_light.isOn():
            self._last_flash_key = None
            return
        lh = st.last_hit[2] if st.last_hit is not None else None
        key = (st.note, lh)
        if key != getattr(self, "_last_flash_key", None):
            if getattr(self, "_last_flash_key", None) is not None and (st.note is not None or lh is not None):
                self.midi_light.flash()
            self._last_flash_key = key

    @guarded
    def _update_status(self) -> None:
        st = self.engine.snapshot()
        if st.running or self.engine.running:
            api = st.hostapi.replace("Windows ", "") + (" excl." if st.exclusive else "")
            self.stats_label.setText(
                f"{api} {st.samplerate / 1000:.1f} kHz  |  input buffer {st.stream_latency_ms:.1f} ms  |  "
                f"note-on dispatch {st.dispatch_ms:.2f} ms  |  "
                f"CPU analysis {st.cpu_analysis_pct:.1f}% / process {st.cpu_process_pct:.1f}%  |  "
                f"hop avg {st.hop_us_avg:.0f} / max {st.hop_us_max:.0f} µs  |  "
                f"overruns {st.overruns}  xruns {st.xruns}  |  "
                f"hits {st.trigger_hits} / unmatched {st.trigger_rejected}")
            self.cpu_label.setText(f"CPU {st.cpu_process_pct:.0f}%")
        else:
            self.stats_label.setText("Stopped")
            self.cpu_label.setText("CPU -")
        self.stats_label.setToolTip(self.stats_label.text())
        f = motion.STATS.summary()["frame"]
        self.ui_label.setText(f"UI {f['median']:.1f} ms" if f["n"] else "UI -")
        self.midi_light.set_on(bool(st.midi_port) and bool(st.running or self.engine.running))
        msgs = []
        if st.notice:
            msgs.append(st.notice)
        if st.error:
            msgs.append(st.error)
        if self._ui_error and time.monotonic() < self._ui_error_until:
            msgs.append(self._ui_error)
        self.error_label.setText("   ".join(msgs))
        self.error_label.setToolTip(self.error_label.text())

    @staticmethod
    def _ui_cost_text() -> str:
        f = motion.STATS.summary()["frame"]
        return f"UI {f['median']:.1f} ms (max {f['max']:.0f})"

    # -- errors / lifecycle ---------------------------------------------------

    def show_error(self, text: str) -> None:
        """Show a message in red in the status bar (used by the excepthook too)."""
        first_line = text.strip().splitlines()[-1] if text.strip() else text
        self._ui_error = first_line
        self._ui_error_until = time.monotonic() + ERROR_HOLD_S
        self.error_label.setText(first_line)
        self.error_label.setToolTip(first_line)
        if self.toast is not None and self.isVisible():
            try:
                self.toast.show_message(first_line)
            except Exception:
                log.exception("could not show the toast")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.focusWidget() is None:
            self.centralWidget().setFocus(Qt.FocusReason.OtherFocusReason)
        if self._intro_enabled and not self._intro_done:
            self._intro_done = True
            QTimer.singleShot(0, self._play_intro)
            QTimer.singleShot(700, self._prewarm_tabs)      # after the pop-in, while nothing else is happening

    def _prewarm_tabs(self) -> None:
        """Polish the widgets of the tabs that are not on screen yet, so the first switch to them is not the one
        frame that stutters (a stylesheet is applied to a widget the first time it is shown)."""
        try:
            for i in range(self.tabs.count()):
                if i == self.tabs.currentIndex():
                    continue
                page = self.tabs.widget(i)
                page.ensurePolished()
                for w in page.findChildren(QWidget):
                    w.ensurePolished()
        except Exception:
            log.exception("could not prewarm the tabs")

    def _play_intro(self) -> None:
        """The two zones of the Play tab pop in once, staggered."""
        try:
            self._intro_anims = pop_in([self.trigger_zone, self.pitch_zone])
        except Exception:
            log.exception("intro animation failed")

    def closeEvent(self, event) -> None:
        try:
            self.poll_timer.stop()
            self.status_timer.stop()
            self.pad_timer.stop()
            self.chord_save_timer.stop()
            if self.window_timer.isActive():
                self.window_timer.stop()
                self._apply_window()
            self._save_settings()
            if self._triggers_ok:
                self._save_triggers()
        except Exception:
            log.exception("error during close")
        self._capture_on_close()      # a take that is still recording is finished and saved first
        try:
            self.engine.shutdown()
        except Exception:
            log.exception("engine shutdown failed")
        super().closeEvent(event)
