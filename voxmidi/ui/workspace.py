"""More of the main window: built-in sound, Notes mode, profiles,
the setup wizard's host side, and the settings API the Settings dialog calls.

This is a mixin for MainWindow (it uses the window's widgets and helpers) so main_window.py
does not grow another 900 lines. Nothing here touches the audio thread; the only calls that
can take a moment are the engine start/stop, the built-in audio start (a one-off ~2 s while
the sound engine is built) and profile save/load, all of which the spec allows.
"""

from __future__ import annotations

import json
import logging
import sys
import time

from PyQt6.QtCore import QProcess, QSettings, Qt, QTimer
from PyQt6.QtWidgets import (QApplication, QComboBox, QDialog, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLabel,
                             QMenu, QMessageBox, QToolButton)

from ..audio import devices as _devices
from ..dsp.scales import CUSTOM
from ..profiles import ProfileError, ProfileStore, apply_profile, build_profile
from .key_tab import NotesModePanel, pcs_text
from .guard import guarded
from . import motion
from .theme import apply_preset, apply_theme, current as current_theme, preset as current_preset, themed
from .widgets import GlyphButton, Knob, ProfileNameButton, StatusToggle

log = logging.getLogger(__name__)

DEFAULT_SOUND_PREFS = {"melody": "Lead", "chords": "Pad", "volume": 0.7,
                       "parts": {"melody": True, "chords": True, "drums": True}}
BLOCK_SIZES = (64, 128, 256, 512)
UI_SCALE_MIN, UI_SCALE_MAX = 100, 200
RESYNC_LATER_MS = 300
SOUND_VOLUME_MAX = 1.5
# Offline-measured detection time (see tools/measure_latency.py): pitch in Hz -> ms from onset to note.
DETECTION_MS = ((155, 27), (262, 21), (440, 19))
TYPICAL_VOICE_HZ = 262
_API_RANK = {"Windows WASAPI": 0, "ASIO": 1, "Windows WDM-KS": 2, "Windows DirectSound": 3, "MME": 4}
ABOUT_TEXT = ("<b>VoxMIDI</b><br>Real-time voice to MIDI.<br><br>"
              "Sing, hum, whistle or beatbox into a microphone and play any instrument in your DAW "
              "(through a virtual MIDI cable such as loopMIDI) or with the built-in sounds.")


def list_output_devices() -> list[tuple[str, int]]:
    """[(label, device index)] of every output device, low-latency drivers first."""
    s = _devices.sd()
    apis = s.query_hostapis()
    rows = []
    for i, d in enumerate(s.query_devices()):
        if d["max_output_channels"] < 1:
            continue
        api = apis[d["hostapi"]]["name"]
        name = " ".join(str(d["name"]).split())
        rows.append((_API_RANK.get(api, 9), name.lower(), f"{name}  [{_devices.short_hostapi(api)}]", i))
    rows.sort()
    return [(label, i) for _, _, label, i in rows]


def latency_text(st, running: bool) -> str:
    """The Settings dialog's readout: input buffer (measured live) + detection (measured offline)."""
    det = dict(DETECTION_MS)[TYPICAL_VOICE_HZ]
    table = ", ".join(f"{hz} Hz {ms} ms" for hz, ms in DETECTION_MS)
    if not running:
        return (f"Start the audio to read the input buffer. Detection takes ~{det} ms for a typical voice "
                f"(measured offline: {table}).")
    buf = float(st.stream_latency_ms)
    return (f"Input buffer {buf:.1f} ms + detection ~{det} ms = ~{buf + det:.0f} ms to a note "
            f"(typical voice, {TYPICAL_VOICE_HZ} Hz). Detection was measured offline: {table}. "
            f"Last note-on dispatch {float(st.dispatch_ms):.2f} ms.")


class WorkspaceMixin:
    # ------------------------------------------------------------------ construction

    def _init_workspace(self, profiles_folder, list_outputs) -> None:
        self._profiles_folder = profiles_folder
        self._profile_store: ProfileStore | None = None
        self._list_outputs = list_outputs or list_output_devices
        self._outputs: list[tuple[str, int]] = []
        self._output_device: int | None = None
        self._sound_prefs = json.loads(json.dumps(DEFAULT_SOUND_PREFS))
        self._current_profile = ""
        self._notes_collecting = False
        self._wizard_device_changed = False
        self._last_message = ""
        self._profile_sig: tuple | None = None
        self._applied_ui_scale = 100

    def _build_profile_browser(self) -> QFrame:
        """[home | prev  Profile name  next | save]: one rounded group in the top bar. Prev / next cycle through
        the saved profiles, the name opens the profile menu, save lights up while there are unsaved changes."""
        self.profile_menu = QMenu("Profiles", self)
        self.profile_menu.aboutToShow.connect(self._rebuild_profile_menu)
        box = QFrame()
        box.setObjectName("profileBrowser")
        themed(box, "QFrame#profileBrowser { background:@recess@; border:1px solid @line@; border-radius:10px; }")
        h = QHBoxLayout(box)
        h.setContentsMargins(3, 2, 3, 2)
        h.setSpacing(0)

        def sep() -> QFrame:
            line = QFrame()
            line.setFixedSize(1, 18)
            themed(line, "background:@line@; border:0;")
            return line

        self.home_btn = GlyphButton("home", "Back to the Play tab", size=28)
        self.home_btn.clicked.connect(lambda _=False: self.tabs.setCurrentIndex(0))
        h.addWidget(self.home_btn)
        h.addWidget(sep())
        self.profile_prev_btn = GlyphButton("chev_left", "Previous profile", size=28, glyph_px=14)
        self.profile_prev_btn.clicked.connect(self._on_profile_prev)
        h.addWidget(self.profile_prev_btn)
        self.profile_btn = ProfileNameButton()
        self.profile_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.profile_btn.setMenu(self.profile_menu)
        h.addWidget(self.profile_btn)
        self.profile_next_btn = GlyphButton("chev_right", "Next profile", size=28, glyph_px=14)
        self.profile_next_btn.clicked.connect(self._on_profile_next)
        h.addWidget(self.profile_next_btn)
        h.addWidget(sep())
        self.profile_save_btn = GlyphButton("save", "Save the profile", size=28)
        self.profile_save_btn.clicked.connect(self._on_profile_save_clicked)
        h.addWidget(self.profile_save_btn)
        self.profile_box = box
        self._refresh_profile_button()
        return box

    def _build_gear_button(self) -> GlyphButton:
        self.gear_menu = QMenu(self)
        self.act_settings = self.gear_menu.addAction("Settings...")
        self.act_settings.triggered.connect(lambda _=False: self.open_settings())
        self.act_setup = self.gear_menu.addAction("Run setup again")
        self.act_setup.triggered.connect(lambda _=False: self.run_setup_wizard())
        self.act_theme = self.gear_menu.addAction("Switch to the light theme")
        self.act_theme.triggered.connect(lambda _=False: self.toggle_theme())
        self.gear_menu.addMenu(self.profile_menu)
        self.gear_menu.addMenu(self.recent_menu)
        self.gear_menu.addSeparator()
        self.act_about = self.gear_menu.addAction("About")
        self.act_about.triggered.connect(lambda _=False: self.show_about())
        self.gear_btn = GlyphButton("gear", "Settings, setup wizard, profiles", size=30, glyph_px=17)
        self.gear_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.gear_btn.setMenu(self.gear_menu)
        self._sync_theme_action()
        return self.gear_btn

    def _sync_theme_action(self) -> None:
        light = current_theme() == "Light"
        self.act_theme.setText("Switch to the dark theme" if light else "Switch to the light theme")

    def _build_sound_controls(self) -> list:
        """The status bar's built-in sound controls: Sound preset combo, volume knob (XS) and the Built-in light."""
        from ..sounds.presets import PRESETS as SOUND_PRESETS
        self.sound_preset_combo = QComboBox()
        for name in SOUND_PRESETS:
            self.sound_preset_combo.addItem(name, name)
        self.sound_preset_combo.setToolTip("The built-in sound used for your voice (more in Settings).")
        themed(self.sound_preset_combo, "QComboBox { min-height:16px; padding:1px 8px 1px 8px; font-size:12px;"
                                        " border-radius:7px; } QComboBox::drop-down { width:18px; }")
        self.sound_preset_combo.setFixedHeight(22)
        self.sound_preset_combo.setMinimumWidth(92)
        self.sound_preset_combo.currentIndexChanged.connect(self._on_sound_preset_combo)
        self.sound_volume = Knob("", "XS")
        self.sound_volume.setRange(0, int(SOUND_VOLUME_MAX * 100))
        self.sound_volume.setDefault(int(DEFAULT_SOUND_PREFS["volume"] * 100))
        self.sound_volume.setValue(int(DEFAULT_SOUND_PREFS["volume"] * 100))
        self.sound_volume.setSingleStep(1)
        self.sound_volume.setPageStep(10)
        self.sound_volume.setAccessibleName("Built-in sound volume")
        self.sound_volume.setFormatter(lambda v: f"Volume {int(v)}%")
        self.sound_volume.setToolTip("Volume of the built-in sound. Double-click to reset.")
        self.sound_volume.valueChanged.connect(self._on_sound_volume)
        self.sound_check = StatusToggle("Built-in")
        self.sound_check.setToolTip("Play your voice and your triggers with the built-in synth and drum kit - "
                                    "no DAW needed. Independent of the MIDI output. Click to switch on or off.")
        self.sound_check.toggled.connect(self._on_sound_toggled)
        self.sound_status = QLabel("")        # "on" while the built-in sound runs (kept for the callers that read it)
        self.sound_status.hide()
        cap = QLabel("Sound")
        themed(cap, "color:@faint@; font-size:12px; font-weight:600;")
        return [cap, self.sound_preset_combo, self.sound_volume, self.sound_check]

    def _build_notes_play(self, layout) -> None:
        self.notes_panel_play = NotesModePanel(compact=True)
        layout.addWidget(self.notes_panel_play)

    def _connect_workspace(self) -> None:
        for panel in (self.key_tab.notes_panel, self.notes_panel_play):
            panel.startRequested.connect(self._on_notes_start)
            panel.doneRequested.connect(self._on_notes_done)
            panel.cancelRequested.connect(self._on_notes_cancel)

    def _load_outputs(self) -> None:
        try:
            self._outputs = list(self._list_outputs())
        except Exception:
            log.exception("could not list output devices")
            self._outputs = []

    def _panels(self):
        return (self.key_tab.notes_panel, self.notes_panel_play)

    # ------------------------------------------------------------------ small dialogs (tests replace these)

    def _message(self, title: str, text: str, kind: str = "info") -> None:
        self._last_message = text
        icon = {"info": QMessageBox.Icon.Information, "warning": QMessageBox.Icon.Warning}.get(
            kind, QMessageBox.Icon.Information)
        QMessageBox(icon, title, text, QMessageBox.StandardButton.Ok, self).exec()

    def _ask_text(self, title: str, label: str, default: str = "") -> str:
        text, ok = QInputDialog.getText(self, title, label, text=default)
        return text.strip() if ok else ""

    def _pick_open_file(self, title: str, filt: str) -> str:
        path, _ = QFileDialog.getOpenFileName(self, title, "", filt)
        return path

    def _pick_save_file(self, title: str, default: str, filt: str) -> str:
        path, _ = QFileDialog.getSaveFileName(self, title, default, filt)
        return path

    # ------------------------------------------------------------------ built-in sound

    def _sound_output_label(self) -> str:
        for label, idx in self._outputs:
            if idx == self._output_device:
                return label
        return ""

    def _wait_cursor(self, on: bool) -> None:
        try:
            if on:
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            else:
                QApplication.restoreOverrideCursor()
        except Exception:
            pass

    def _ensure_sound(self) -> None:
        """Make sure the engine has its sound object (the first build takes ~2 s), with our settings in it."""
        if self.engine.sound is None:
            self._wait_cursor(True)
            try:
                self.engine.set_sound_presets()
            finally:
                self._wait_cursor(False)
            self._push_sound_prefs()

    def _push_sound_prefs(self) -> None:
        p = self._sound_prefs
        self.engine.set_sound_presets(melody=p["melody"], chords=p["chords"])
        self.engine.set_sound_volume(p["volume"])
        s = self.engine.sound
        if s is not None:
            s.enabled.update(p["parts"])   # parts on/off are set directly on engine.sound (no engine setter)

    def _enable_sound(self) -> None:
        s = self.engine.sound
        if s is not None and getattr(s, "device", None) != self._output_device:
            self.engine.set_sound_enabled(False)
            self.engine.sound = None      # a different output device: build a fresh sound engine
        self._wait_cursor(True)
        try:
            self.engine.set_sound_enabled(True, self._output_device)
        finally:
            self._wait_cursor(False)
        self._push_sound_prefs()

    @guarded
    def _on_sound_toggled(self, on: bool) -> None:
        try:
            if on:
                self._enable_sound()
                self.sound_status.setText("on")
                self._sound_error = ""
            else:
                self.engine.set_sound_enabled(False)
                self.sound_status.setText("")
        except Exception as exc:
            log.exception("built-in sound failed")
            self._set_quiet(self.sound_check.setChecked, False, self.sound_check)
            self.sound_status.setText("")
            self.show_error(f"built-in sound: {exc}")
            self._sound_error = str(exc)
        self._save_settings()

    @guarded
    def _on_sound_preset_combo(self, *_) -> None:
        """The status bar's Sound combo: remember the preset, and push it now when the built-in sound exists."""
        name = str(self.sound_preset_combo.currentData())
        if name == self._sound_prefs.get("melody"):
            return
        if self.engine.sound is not None or self.sound_check.isChecked():
            self.set_sound_preset("melody", name)
        else:
            self._sound_prefs["melody"] = name
            self._save_settings()

    def _sync_sound_combo(self) -> None:
        i = self.sound_preset_combo.findData(self._sound_prefs.get("melody"))
        if i >= 0 and i != self.sound_preset_combo.currentIndex():
            self._set_quiet(self.sound_preset_combo.setCurrentIndex, i, self.sound_preset_combo)

    @guarded
    def _on_sound_volume(self, value: int) -> None:
        self._sound_prefs["volume"] = int(value) / 100.0
        self.engine.set_sound_volume(self._sound_prefs["volume"])
        self._save_settings()

    def set_builtin_sound(self, on: bool) -> None:
        self.sound_check.setChecked(bool(on))   # the toggle handler does the rest

    def set_output_device(self, index: int | None) -> None:
        self._output_device = None if index is None else int(index)
        if self.sound_check.isChecked():
            self._on_sound_toggled(True)        # re-open on the new device
        self._save_settings()

    def set_sound_preset(self, which: str, name: str) -> None:
        if which not in ("melody", "chords"):
            raise ValueError("which must be 'melody' or 'chords'")
        self._sound_prefs[which] = name
        self._ensure_sound()
        try:
            self.engine.set_sound_presets(**{which: name})
        except Exception as exc:
            self.show_error(str(exc))
        if which == "melody":
            self._sync_sound_combo()
        self._save_settings()

    def set_sound_part(self, part: str, on: bool) -> None:
        if part not in ("melody", "chords", "drums"):
            raise ValueError("part must be melody, chords or drums")
        self._sound_prefs["parts"][part] = bool(on)
        self._ensure_sound()
        s = self.engine.sound
        if s is not None:
            s.enabled[part] = bool(on)
        self._save_settings()

    def _sync_sound_from_engine(self) -> None:
        """After a profile: show the sound settings the engine now has."""
        if self.engine.sound is None:
            return
        d = self.engine.sound_settings()
        self._sound_prefs.update(melody=d["melody"], chords=d["chords"], volume=float(d["volume"]),
                                 parts=dict(d["parts"]))
        self._set_quiet(self.sound_volume.setValue, int(round(self._sound_prefs["volume"] * 100)), self.sound_volume)
        self._sync_sound_combo()

    # ------------------------------------------------------------------ settings API (Settings dialog)

    def set_input_device(self, index) -> None:
        i = self.input_combo.findData(index)
        if i >= 0:
            self.input_combo.setCurrentIndex(i)   # same path as the top-row combo: saves, restarts if running

    def set_exclusive(self, on: bool) -> None:
        self.exclusive_check.setChecked(bool(on))

    def set_blocksize(self, n: int) -> None:
        n = int(n)
        if n not in BLOCK_SIZES:
            raise ValueError(f"buffer size must be one of {BLOCK_SIZES}")
        self.engine.config.blocksize = n
        self._save_settings()
        self._restart_if_running()               # the stream is reopened with the new size

    def set_port(self, name) -> None:
        i = self.port_combo.findData(name)
        if i >= 0:
            self.port_combo.setCurrentIndex(i)

    def set_theme(self, name: str) -> str:
        applied = apply_theme(QApplication.instance(), name)
        try:
            self.settings.setValue("theme", applied)
            self.settings.sync()
        except Exception:
            log.exception("could not save the theme")
        self._after_look_change()
        return applied

    def toggle_theme(self) -> str:
        return self.set_theme("Light" if current_theme() == "Dark" else "Dark")

    def set_preset(self, name: str) -> str:
        """Settings -> Appearance -> Colour: switch the colour preset live and remember it (QSettings key "accent")."""
        applied = apply_preset(QApplication.instance(), str(name))
        try:
            self.settings.setValue("accent", applied)
            self.settings.sync()
        except Exception:
            log.exception("could not save the colour preset")
        self._after_look_change()
        return applied

    def preset(self) -> str:
        return current_preset()

    def _after_look_change(self) -> None:
        """After a theme or colour change: redo the pieces that carry their own colour."""
        try:
            self._sync_theme_action()
            self.key_tab.refresh_theme()
            self._refresh_profile_button()
        except Exception:
            log.exception("could not refresh after a look change")

    def _read_reduce_motion(self) -> bool:
        try:
            on = bool(self.settings.value(motion.SETTING_KEY, False, type=bool))
            motion.set_live(bool(self.settings.value(motion.LIVE_KEY, False, type=bool)))
        except Exception:
            on = False
        motion.set_reduced(on)
        return on

    def reduce_motion(self) -> bool:
        return motion.reduced()

    def live_motion(self) -> bool:
        """The saved "Bounce on notes and pads" choice (Reduce motion overrides it while on)."""
        return motion.live_choice()

    def set_live_motion(self, on: bool) -> None:
        """Settings -> Appearance -> Bounce on notes and pads (the note-name pop and the pad spring)."""
        motion.set_live(bool(on))
        try:
            self.settings.setValue(motion.LIVE_KEY, bool(on))
            self.settings.sync()
        except Exception:
            log.exception("could not save the live-motion setting")

    def set_reduce_motion(self, on: bool) -> None:
        """Settings -> Appearance -> Reduce motion: every animation becomes an instant change."""
        on = bool(on)
        motion.set_reduced(on)
        try:
            self.settings.setValue(motion.SETTING_KEY, on)
            self.settings.sync()
        except Exception:
            log.exception("could not save the motion setting")
        if on:
            self.top_bar.set_live(False)
            self.status_dot.set_live(False)
        else:
            self._show_run_state(bool(self.engine.running))

    def set_ui_scale(self, pct: int) -> None:
        pct = max(UI_SCALE_MIN, min(UI_SCALE_MAX, int(pct)))
        self.settings.setValue("ui_scale", pct)
        self.settings.sync()

    def ui_scale(self) -> int:
        try:
            return max(UI_SCALE_MIN, min(UI_SCALE_MAX, int(self.settings.value("ui_scale", 100, type=int))))
        except Exception:
            return 100

    def ui_scale_pending(self) -> bool:
        return self.ui_scale() != self._applied_ui_scale

    def restart_app(self) -> None:
        """Start a fresh copy of the app and quit this one (used after a GUI scale change)."""
        args = list(sys.argv[1:])
        if getattr(sys, "frozen", False):
            program, argv = sys.executable, args
        else:
            program, argv = sys.executable, ["-m", "voxmidi"] + args
        self.close()   # closeEvent saves everything and shuts the engine down
        QProcess.startDetached(program, argv)
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def apply_pitch_range(self, fmin: float, fmax: float) -> str:
        """Returns "" or the reason the engine refused the range (the engine is left as it was)."""
        try:
            self.engine.set_pitch_range(float(fmin), float(fmax))
        except ValueError as exc:
            self.show_error(str(exc))
            return str(exc)
        self._save_settings()
        return ""

    def apply_input_gain(self, db: float) -> str:
        try:
            self.engine.set_input_gain_db(float(db))
        except ValueError as exc:
            self.show_error(str(exc))
            return str(exc)
        self._sync_gain_knob()
        self._save_settings()
        return ""

    def _sync_gain_knob(self) -> None:
        """Show the engine's input gain on the header knob (the knob counts half decibels)."""
        try:
            v = int(round(float(self.engine.config.input_gain_db) * 2.0))
            self._set_quiet(self.gain_knob.setValue, max(self.gain_knob.minimum(), min(self.gain_knob.maximum(), v)),
                            self.gain_knob)
        except Exception:
            log.exception("could not sync the gain knob")

    def open_settings(self) -> None:
        from .settings_dialog import SettingsDialog
        dlg = SettingsDialog(self)
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()

    def show_about(self) -> None:
        try:
            from importlib.metadata import version
            v = version("voxmidi")
        except Exception:
            v = ""
        self._message("About VoxMIDI", ABOUT_TEXT + (f"<br><br>Version {v}" if v else ""))

    # ------------------------------------------------------------------ persistence of these settings

    def _write_workspace_settings(self, s: QSettings) -> None:
        cfg = self.engine.config
        s.setValue("input_gain_db", float(cfg.input_gain_db))
        s.setValue("fmin", float(cfg.fmin))
        s.setValue("fmax", float(cfg.fmax))
        s.setValue("blocksize", int(cfg.blocksize))
        s.setValue("sound_enabled", bool(self.sound_check.isChecked()))
        s.setValue("sound_output", self._sound_output_label())
        s.setValue("sound_prefs", json.dumps(self._sound_prefs, separators=(",", ":")))
        s.setValue("current_profile", self._current_profile)
        s.setValue(motion.SETTING_KEY, motion.reduced())
        s.setValue(motion.LIVE_KEY, bool(motion._LIVE))

    def _restore_workspace_settings(self, s: QSettings) -> None:
        eng = self.engine
        try:
            bs = int(s.value("blocksize", eng.config.blocksize, type=int))
            if bs in BLOCK_SIZES:
                eng.config.blocksize = bs
        except Exception:
            log.exception("could not restore the buffer size")
        try:
            eng.set_input_gain_db(float(s.value("input_gain_db", 0.0, type=float)))
            eng.set_pitch_range(float(s.value("fmin", eng.config.fmin, type=float)),
                                float(s.value("fmax", eng.config.fmax, type=float)))
        except Exception:
            log.exception("could not restore the gain / pitch range")
        try:
            raw = s.value("sound_prefs", "", type=str)
            if isinstance(raw, (list, tuple)):
                raw = ",".join(str(x) for x in raw)
            if raw:
                d = json.loads(raw)
                if isinstance(d, dict):
                    from ..sounds.presets import PRESETS
                    mel, ch = d.get("melody"), d.get("chords")
                    # a preset that no longer exists must not block the built-in sound
                    self._sound_prefs["melody"] = mel if mel in PRESETS else "Lead"
                    self._sound_prefs["chords"] = ch if ch in PRESETS else "Pad"
                    vol = float(d.get("volume", 0.7))
                    if vol != vol or vol in (float("inf"), float("-inf")):
                        vol = 0.7  # json.loads accepts NaN; min/max would turn it into the maximum
                    self._sound_prefs["volume"] = max(0.0, min(SOUND_VOLUME_MAX, vol))
                    parts = d.get("parts") or {}
                    for k in ("melody", "chords", "drums"):
                        self._sound_prefs["parts"][k] = bool(parts.get(k, True))
        except Exception:
            log.exception("could not restore the sound settings")
        self._set_quiet(self.sound_volume.setValue, int(round(self._sound_prefs["volume"] * 100)), self.sound_volume)
        self._sync_sound_combo()
        self._sync_gain_knob()
        label = s.value("sound_output", "", type=str)
        self._output_device = next((i for lab, i in self._outputs if lab == label), None) if label else None
        # remembered, not yet applied: the engine's audio starts in run_startup_tasks()
        self._set_quiet(self.sound_check.setChecked, bool(s.value("sound_enabled", False, type=bool)),
                        self.sound_check)
        self._current_profile = s.value("current_profile", "", type=str)
        self._applied_ui_scale = self.ui_scale()

    # ------------------------------------------------------------------ start-up

    def needs_first_setup(self) -> bool:
        return not self.settings.value("setup_done", False, type=bool)

    def mark_setup_done(self) -> None:
        self.settings.setValue("setup_done", True)
        self.settings.sync()

    def run_setup_wizard(self) -> bool:
        from .wizard import SetupWizard
        wiz = SetupWizard(self)
        try:
            accepted = wiz.exec() == QDialog.DialogCode.Accepted
            err = wiz.apply_error
        finally:
            wiz.deleteLater()
        if err:
            self._message("Setup", f"The setup was applied, but: {err}", "warning")
        return accepted

    def maybe_run_first_setup(self) -> bool:
        """First launch only: show the wizard. The flag is set before it opens, so a crash can never loop."""
        if not self.needs_first_setup():
            return False
        self.mark_setup_done()
        self.run_setup_wizard()
        return True

    def run_startup_tasks(self) -> None:
        """Called once after the window is shown: setup wizard on the first launch, otherwise the saved
        built-in sound state and (only when no profile is current) an offer to load the last profile."""
        try:
            if self.maybe_run_first_setup():
                return
            if self.sound_check.isChecked():
                self._on_sound_toggled(True)
            self.maybe_offer_last_profile()
        except Exception:
            log.exception("start-up tasks failed")

    def maybe_offer_last_profile(self) -> bool:
        """The app comes back in the state it was left in, so a profile is only offered when none is
        current (e.g. after the settings were reset) but one was used before."""
        if self._current_profile:
            return False
        last = self._store().last_used()
        if not last:
            return False
        if self._confirm("Load profile", f"Load your last profile '{last}'?"):
            return self.profile_load(last)
        return False

    # ------------------------------------------------------------------ setup wizard: host side

    def setup_input_choices(self):
        return [(self.input_combo.itemText(i), self.input_combo.itemData(i)) for i in range(self.input_combo.count())]

    def setup_current_input(self):
        return self.input_combo.currentData()

    def setup_port_choices(self):
        try:
            return list(self._list_ports())
        except Exception:
            log.exception("could not list MIDI ports")
            return []

    def setup_current_port(self):
        cur = self.port_combo.currentData()
        if cur:
            return cur
        try:
            return self._find_virtual_port()
        except Exception:
            return None

    def setup_output_choices(self):
        return list(self._outputs)

    def setup_sound_state(self):
        return self.sound_check.isChecked(), self._output_device

    def setup_start_audio(self, index) -> str:
        """The wizard needs audio. Returns "" or the error. The engine is left running either way it succeeded."""
        eng = self.engine
        cfg = eng.config
        want_excl = self.exclusive_check.isChecked()
        if eng.running and cfg.device == index and cfg.exclusive == want_excl:
            return ""
        try:
            if eng.running:
                eng.stop()
            cfg.device, cfg.exclusive = index, want_excl
            eng.start()
        except Exception as exc:
            log.exception("wizard could not start the audio")
            try:
                eng.stop()
            except Exception:
                pass
            self._sync_run_button()
            return str(exc) or type(exc).__name__
        self._wizard_device_changed = index != self.input_combo.currentData()
        self._sync_run_button()
        return ""

    def setup_cancelled(self) -> None:
        """Cancel: earlier settings stay as they were (the audio keeps running, on the microphone it had)."""
        try:
            self.engine.cancel_measure()
        except Exception:
            pass
        self._apply_device_to_config()
        if self._wizard_device_changed:
            self._wizard_device_changed = False
            self._restart_if_running()
        self.mark_setup_done()
        self._sync_run_button()

    def setup_check_profile_name(self, name: str) -> str:
        if not name.strip():
            return "Type a name for the profile, or untick the box."
        try:
            if self._store().exists(name):
                return f"A profile called '{name}' already exists. Choose another name."
            from ..profiles import _clean_name
            _clean_name(name)
        except ProfileError as exc:
            return str(exc)
        return ""

    def setup_apply(self, choice: dict, rec: dict, profile_name) -> str:
        """The wizard's Apply. Returns "" or what went wrong after the settings were applied."""
        problems = []
        i = self.input_combo.findData(choice.get("input"))
        if i >= 0 and i != self.input_combo.currentIndex():
            self._set_quiet(self.input_combo.setCurrentIndex, i, self.input_combo)
        self._apply_device_to_config()           # the engine already runs on this microphone
        self._wizard_device_changed = False
        j = self.port_combo.findData(choice.get("port"))
        if j >= 0 and j != self.port_combo.currentIndex():
            self._set_quiet(self.port_combo.setCurrentIndex, j, self.port_combo)
            self._on_port_changed()
        self._output_device = choice.get("output")
        want_sound = bool(choice.get("sound"))
        self._set_quiet(self.sound_check.setChecked, want_sound, self.sound_check)
        self._on_sound_toggled(want_sound)
        try:
            self.engine.apply_calibration(rec)
        except Exception as exc:
            log.exception("apply_calibration failed")
            problems.append(f"calibration: {exc}")
        self._resync_from_engine()
        self._save_settings()
        self.mark_setup_done()
        if profile_name:
            err = self._save_profile_named(profile_name, report=False)
            if err:
                problems.append(f"profile: {err}")
        self._sync_run_button()
        return "; ".join(problems)

    # ------------------------------------------------------------------ resync after settings changed under the UI

    def _resync_from_engine(self, later: bool = True) -> None:
        """Make every control show what the engine now has (after a profile or a calibration)."""
        eng = self.engine
        perf = eng.performance_settings()
        q = self._set_quiet
        gate = int(round(max(self.gate_slider.minimum(), min(self.gate_slider.maximum(), perf["gate_db"]))))
        q(self.gate_slider.setValue, gate, self.gate_slider)
        self.meter.set_gate(gate)
        self._sync_gain_knob()
        q(self.channel_spin.setValue, int(perf["melody_channel"]) + 1, self.channel_spin)
        q(self.trig_channel_spin.setValue, int(perf["trigger_channel"]) + 1, self.trig_channel_spin)
        q(self.pitch_check.setChecked, bool(perf["pitch_enabled"]), self.pitch_check)
        q(self.octave_spin.setValue, int(perf["octave"]), self.octave_spin)
        st = max(0, min(100, int(round(float(perf["stickiness"]) * 100))))
        q(self.stickiness_slider.setValue, st, self.stickiness_slider)
        bd = perf["bend"]
        q(self.bend_check.setChecked, bool(bd["enabled"]), self.bend_check)
        q(self.bend_mode_combo.setCurrentIndex, max(0, self.bend_mode_combo.findData(bd["mode"])), self.bend_mode_combo)
        q(self.bend_range_spin.setValue, int(bd["range"]), self.bend_range_spin)
        self._mirror_to_assign()
        self._sync_bend_enabled()
        q(self.triggers_check.setChecked, bool(perf["triggers_enabled"]), self.triggers_check)
        self.pad_host.setEnabled(bool(perf["triggers_enabled"]))
        w = max(self.trig_window_slider.minimum(), min(self.trig_window_slider.maximum(),
                                                       int(round(float(perf["trigger_window_ms"])))))
        q(self.trig_window_slider.setValue, w, self.trig_window_slider)

        kd = perf["key"]
        custom = self._norm_custom(kd.get("custom"))
        self._muted_pcs = frozenset(int(p) for p in kd.get("muted_pcs", ()))
        self._muted_notes = frozenset(int(n) for n in kd.get("muted_notes", ()))
        self.wheel.set_muted(self._muted_pcs)
        self.piano.set_muted(self._muted_pcs, self._muted_notes)
        now = time.monotonic()
        self._key_hold_until = now + 0.6      # a running engine applies the key a moment later: do not echo the old one
        self._mute_hold_until = now + 0.6
        self._sync_play_combos(int(kd["root"]), str(kd["scale"]))
        self._show_key(int(kd["root"]), str(kd["scale"]), bool(perf["auto_key"]), custom=custom)

        self._sync_tracker_widgets()
        self._hold_chords()
        self._sync_chords(eng.snapshot(), force=True)
        self._trig_sig = None
        self._refresh_trigger_ui()
        self._sync_sound_from_engine()
        if later and self._engine_running() and not self._restoring:
            # A running engine applies queued settings on its analysis thread a few ms from now: look again.
            QTimer.singleShot(RESYNC_LATER_MS, self._resync_later)

    @guarded
    def _resync_later(self) -> None:
        self._resync_from_engine(later=False)
        if self._current_profile:
            self._mark_profile_clean()     # the engine had a moment to apply the profile: this is the saved state

    # ------------------------------------------------------------------ Notes mode

    @guarded
    def _on_notes_start(self, *_) -> None:
        if not self._engine_running():
            self.show_error("Press Start first - Notes mode listens to your singing")
            return
        try:
            self.engine.start_note_collect()
        except Exception as exc:
            log.exception("start_note_collect failed")
            self.show_error(f"Notes mode: {exc}")
            return
        self._notes_collecting = True
        for p in self._panels():
            p.set_collecting(True, (), 0.0)

    @guarded
    def _on_notes_done(self, *_) -> None:
        if not self._notes_collecting:
            return
        self._notes_collecting = False
        try:
            pcs = tuple(int(p) for p in self.engine.stop_note_collect(apply_key=True))
        except Exception as exc:
            log.exception("stop_note_collect failed")
            self.show_error(f"Notes mode: {exc}")
            for p in self._panels():
                p.show_message("Notes mode failed - the key was not changed.")
            return
        if len(pcs) >= 2:
            custom = tuple(pc in pcs for pc in range(12))
            self._hold_key()
            self._set_quiet(self.auto_check.setChecked, False, self.auto_check)
            self._show_key(pcs[0], CUSTOM, auto=False, custom=custom)
            self._save_settings()
            for p in self._panels():
                p.show_locked(pcs)
        else:
            heard = f" (only {pcs_text(pcs)})" if pcs else ""
            for p in self._panels():
                p.show_message(f"Fewer than 2 notes heard{heard} - the key was not changed. "
                               "Press Notes mode and sing the whole melody.")

    @guarded
    def _on_notes_cancel(self, *_) -> None:
        was, self._notes_collecting = self._notes_collecting, False
        if was:
            try:
                self.engine.stop_note_collect(apply_key=False)
            except Exception:
                log.exception("stop_note_collect failed")
        for p in self._panels():
            p.show_message("")

    def _sync_notes(self, st) -> None:
        """While listening: the notes heard so far, from the engine state."""
        if not self._notes_collecting:
            return
        if not self._engine_running():
            self._on_notes_cancel()
            self.show_error("Notes mode stopped because the audio stopped")
            return
        if st.note_collecting:
            for p in self._panels():
                p.set_collecting(True, st.note_collect_pcs, st.note_collect_s)

    # ------------------------------------------------------------------ profiles

    def _store(self) -> ProfileStore:
        if self._profile_store is None:
            self._profile_store = ProfileStore(self._profiles_folder)
        return self._profile_store

    def profile_names(self) -> list[str]:
        try:
            return self._store().list()
        except Exception:
            log.exception("could not list profiles")
            return []

    def _refresh_profile_button(self) -> None:
        name = self._current_profile
        text = f"Profile: {name}" if name else "Profile: (none)"
        self.profile_btn.setText(text if len(text) <= 32 else text[:31] + "…")
        self.profile_btn.set_display(name)
        self.profile_btn.setToolTip(f"Current profile: {name or 'none'}. Click for the profile list; the arrows "
                                    f"cycle through your saved profiles.")
        names = self.profile_names()
        have = bool(names)
        self.profile_prev_btn.setEnabled(have)
        self.profile_next_btn.setEnabled(have)
        self._refresh_save_button()

    @guarded
    def _on_profile_prev(self, *_) -> None:
        self.profile_step(-1)

    @guarded
    def _on_profile_next(self, *_) -> None:
        self.profile_step(1)

    @guarded
    def _on_profile_save_clicked(self, *_) -> None:
        self.profile_save()

    def _refresh_save_button(self) -> None:
        """The save button is a primary-filled square while the setup differs from the saved profile."""
        dirty = self.profile_is_dirty()
        self.profile_save_btn.set_active(dirty)
        name = self._current_profile
        if dirty:
            self.profile_save_btn.setToolTip(f"Unsaved changes: click to save the profile '{name}'.")
        elif name:
            self.profile_save_btn.setToolTip(f"The profile '{name}' is saved. Click to save it again.")
        else:
            self.profile_save_btn.setToolTip("Save the current setup as a profile.")

    def profile_is_dirty(self) -> bool:
        """True when a profile is current and the setup has changed since it was loaded or saved."""
        return bool(self._current_profile) and self._profile_sig is not None and self._setup_sig() != self._profile_sig

    def _setup_sig(self) -> tuple:
        """A cheap fingerprint of everything a profile keeps (compared with the one taken at load / save)."""
        eng = self.engine
        try:
            root, scale, custom = self._key_now
            return (int(self.gate_slider.value()), int(root), scale, custom, self.channel_spin.value(),
                    self.pitch_check.isChecked(), self.octave_spin.value(), self.stickiness_slider.value(),
                    self.bend_check.isChecked(), self.bend_mode_combo.currentData(), self.bend_range_spin.value(),
                    self.auto_check.isChecked(), self.triggers_check.isChecked(), self.trig_channel_spin.value(),
                    self.trig_window_slider.value(), tuple(sorted(self._muted_pcs)), tuple(sorted(self._muted_notes)),
                    self._tracker_json(), self._chord_json(), json.dumps(self._sound_prefs, sort_keys=True),
                    round(float(eng.config.input_gain_db), 2), round(float(eng.config.fmin), 1),
                    round(float(eng.config.fmax), 1))
        except Exception:
            log.exception("could not fingerprint the setup")
            return ()

    def _mark_profile_clean(self) -> None:
        self._profile_sig = self._setup_sig()
        self._refresh_save_button()

    def profile_step(self, delta: int) -> bool:
        """Prev / next: load the neighbouring saved profile, wrapping around. Returns True when one was loaded."""
        names = self.profile_names()
        if not names:
            self.show_error("No saved profiles yet - press the save button to make one")
            return False
        cur = self._current_profile
        if cur in names:
            i = (names.index(cur) + int(delta)) % len(names)
        else:
            i = 0 if delta > 0 else len(names) - 1
        return self.profile_load(names[i])

    def _set_current_profile(self, name: str) -> None:
        self._current_profile = name or ""
        self._save_settings()
        self._profile_sig = self._setup_sig() if self._current_profile else None
        self._refresh_profile_button()

    def _profile_error(self, exc: Exception) -> None:
        text = str(exc) or type(exc).__name__
        log.warning("profile error: %s", text)
        self.show_error(text)
        self._message("Profiles", text, "warning")

    @guarded
    def _rebuild_profile_menu(self, *_) -> None:
        m = self.profile_menu
        m.clear()
        names = self.profile_names()
        cur = self._current_profile
        a = m.addAction(f"Save '{cur}'".replace("&", "&&") if cur else "Save")
        a.triggered.connect(lambda _=False: self.profile_save())
        a = m.addAction("Save as...")
        a.triggered.connect(lambda _=False: self.profile_save_as())
        m.addSeparator()
        for kind, title in (("load", "Load"), ("rename", "Rename"), ("delete", "Delete"), ("export", "Export")):
            sub = m.addMenu(title)
            sub.setEnabled(bool(names))
            for n in names:
                act = sub.addAction(n.replace("&", "&&"))
                if n == cur:
                    act.setCheckable(True)
                    act.setChecked(True)
                act.triggered.connect(lambda _=False, n=n, k=kind: self._profile_action(k, n))
        m.addSeparator()
        a = m.addAction("Import...")
        a.triggered.connect(lambda _=False: self.profile_import())

    def _profile_action(self, kind: str, name: str) -> None:
        {"load": self.profile_load, "rename": self.profile_rename, "delete": self.profile_delete,
         "export": self.profile_export}[kind](name)

    def _save_profile_named(self, name: str, notes: str = "", report: bool = True) -> str:
        """Build a profile from the engine and store it. Returns "" or the error text."""
        try:
            self._save_triggers()
            prof = build_profile(self.engine, name, notes)
            saved = self._store().save(name, prof)
            self._store().last_used(saved)
        except ProfileError as exc:
            if report:
                self._profile_error(exc)
            return str(exc)
        except OSError as exc:
            if report:
                self._profile_error(exc)
            return str(exc)
        self._set_current_profile(saved)
        return ""

    def profile_save(self, name: str | None = None) -> bool:
        name = name or self._current_profile
        if not name:
            return self.profile_save_as()
        return self._save_profile_named(name) == ""

    def profile_save_as(self, name: str | None = None) -> bool:
        if name is None:
            name = self._ask_text("Save profile as", "Profile name:", self._current_profile)
        if not name:
            return False
        if self._store().exists(name) and name != self._current_profile:
            if not self._confirm("Overwrite profile", f"A profile called '{name}' already exists. Replace it?"):
                return False
        return self._save_profile_named(name) == ""

    def profile_load(self, name: str) -> bool:
        try:
            prof = self._store().load(name)
            apply_profile(self.engine, prof)     # all or nothing: an error leaves the engine untouched
        except ProfileError as exc:
            self._profile_error(exc)
            return False
        except Exception as exc:    # a bug or an unexpected file problem must not take the window down
            log.exception("loading profile %r failed", name)
            self._profile_error(ProfileError(f"could not load '{name}': {exc}"))
            return False
        self._resync_from_engine()
        self._triggers_ok = True
        self._save_triggers()
        try:
            self._store().last_used(name)
        except ProfileError:
            pass
        self._set_current_profile(name)
        return True

    def profile_rename(self, old: str, new: str | None = None) -> bool:
        if new is None:
            new = self._ask_text("Rename profile", f"New name for '{old}':", old)
        if not new or new == old:
            return False
        try:
            saved = self._store().rename(old, new)
        except ProfileError as exc:
            self._profile_error(exc)
            return False
        if self._current_profile == old:
            self._set_current_profile(saved)
        return True

    def profile_delete(self, name: str) -> bool:
        if not self._confirm("Delete profile", f"Delete the profile '{name}'? This cannot be undone."):
            return False
        try:
            self._store().delete(name)
        except ProfileError as exc:
            self._profile_error(exc)
            return False
        if self._current_profile == name:
            self._set_current_profile("")
        return True

    def profile_export(self, name: str, path: str | None = None) -> bool:
        if path is None:
            path = self._pick_save_file("Export profile", f"{name}.json", "VoxMIDI profile (*.json)")
        if not path:
            return False
        try:
            self._store().export(name, path)
        except (ProfileError, OSError) as exc:
            self._profile_error(exc)
            return False
        return True

    def profile_import(self, path: str | None = None) -> str:
        """Add a profile file. Returns the name it was stored under ('' on failure or cancel)."""
        if path is None:
            path = self._pick_open_file("Import profile", "VoxMIDI profile (*.json)")
        if not path:
            return ""
        try:
            name = self._store().import_(path)
        except (ProfileError, OSError) as exc:
            self._profile_error(exc)
            return ""
        self.show_error(f"Imported profile '{name}'")
        return name
