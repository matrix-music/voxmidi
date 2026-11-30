"""VoxMIDI application entry point."""

from __future__ import annotations

import faulthandler
import logging
import logging.handlers
import os
import sys
import threading
import traceback
from pathlib import Path

from PyQt6.QtCore import QObject, QSettings, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import QApplication

log = logging.getLogger("voxmidi")

ORG, APP = "VoxMIDI", "VoxMIDI"
UI_SCALE_MIN, UI_SCALE_MAX = 100, 200


# -- frozen (PyInstaller) support ------------------------------------------------------------------

def is_frozen() -> bool:
    """True when running from a PyInstaller build."""
    return bool(getattr(sys, "frozen", False))


def resource_root() -> Path:
    """Folder that holds the `voxmidi` package's data: PyInstaller's bundle dir when frozen
    (`sys._MEIPASS`, i.e. dist/VoxMIDI/_internal), else the source tree that contains `voxmidi/`."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", None) or Path(sys.executable).resolve().parent)
    return Path(__file__).resolve().parent.parent


def resource_path(*parts: str) -> Path:
    """Path of a bundled data file, e.g. resource_path("voxmidi", "sounds", "kit", "kick.wav")."""
    return resource_root().joinpath(*parts)


def user_data_dir(env=None) -> Path:
    """The per-user data folder, <LOCALAPPDATA>/VoxMIDI (under the home folder when LOCALAPPDATA is not set)."""
    env = os.environ if env is None else env
    return Path(env.get("LOCALAPPDATA") or Path.home()) / "VoxMIDI"


def heal_numba_cache(cache: Path) -> bool:
    """Load every numba cache file the way numba does (index: version + pickled (stamp, overloads); data:
    pickled tuple). numba lets an unpickling error escape, so one truncated or garbled file would break
    every start until the folder was deleted by hand. Any failure -> wipe the folder (numba recompiles,
    ~2 s once). Returns True when it had to wipe."""
    import pickle
    import shutil
    try:
        for idx in cache.rglob("*.nbi"):
            with open(idx, "rb") as f:
                pickle.load(f)
                _stamp, overloads = pickle.loads(f.read())
            for name in overloads.values():
                data = idx.parent / name
                if data.exists():
                    pickle.loads(data.read_bytes())
        return False
    except Exception:  # any unreadable file: start the cache afresh
        shutil.rmtree(cache, ignore_errors=True)
        try:
            cache.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        return True


def prepare_frozen_runtime(env=None, dup2=None) -> dict:
    """Make a windowed/frozen process safe to run. Call first thing in main(), before anything logs.

    * A windowed build has sys.stdout/sys.stderr = None; print() and logging's StreamHandler would crash
      or silently kill threads. Both streams (and the OS-level fds 1/2, which child processes inherit)
      go to <user data>/logs/console.log instead, and faulthandler writes native crash dumps there.
    * numba's @njit(cache=True) would write next to the modules, i.e. inside the install folder (read-only
      under Program Files); NUMBA_CACHE_DIR points to a per-user folder. This has to be set before numba
      is imported, which main() guarantees (numba is only pulled in by the lazy MainWindow import).
    Returns what was done (for the self-check and the tests).
    """
    env = os.environ if env is None else env
    dup2 = os.dup2 if dup2 is None else dup2     # (a parameter so the tests never touch the real fds)
    done: dict = {}
    if is_frozen() and not env.get("NUMBA_CACHE_DIR"):
        cache = user_data_dir(env) / "numba_cache"
        try:
            cache.mkdir(parents=True, exist_ok=True)
            env["NUMBA_CACHE_DIR"] = str(cache)
        except OSError:
            pass
    if env.get("NUMBA_CACHE_DIR"):
        done["numba_cache"] = env["NUMBA_CACHE_DIR"]
        if is_frozen() and heal_numba_cache(Path(env["NUMBA_CACHE_DIR"])):
            done["numba_cache_healed"] = True
    missing = [n for n in ("stdout", "stderr") if getattr(sys, n) is None]
    if is_frozen() and not missing:
        # streams already live (a console run, or a second call after redirecting): no new handle
        faulthandler.enable(file=sys.stderr, all_threads=True)
        done["console_log"] = getattr(sys.stderr, "name", "stderr")
    elif missing:
        try:
            logs = user_data_dir(env) / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            target = logs / "console.log"
            f = open(target, "a", buffering=1, encoding="utf-8", errors="replace")
            for name, fd in (("stdout", 1), ("stderr", 2)):
                if getattr(sys, name) is None:
                    setattr(sys, name, f)
                    try:
                        dup2(f.fileno(), fd)
                    except OSError:
                        pass
            # (Windows: faulthandler also logs harmless first-chance COM exceptions Qt raises and handles itself,
            # e.g. code 0x8001010d in app.exec(); the app keeps running after those lines)
            faulthandler.enable(file=f, all_threads=True)
            done["console_log"] = str(target)
        except Exception:
            # no log folder: still never leave a None stream behind
            for name in ("stdout", "stderr"):
                if getattr(sys, name) is None:
                    setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
            done["console_log"] = os.devnull
    return done


def app_settings() -> QSettings:
    """The app's settings: the registry (HKEY_CURRENT_USER, Software/VoxMIDI), or the INI file named by the
    VOXMIDI_SETTINGS environment variable - so a smoke test of the built exe never reads or
    writes the user's real settings (set LOCALAPPDATA too for profiles, triggers and logs)."""
    ini = os.environ.get("VOXMIDI_SETTINGS")
    if ini:
        return QSettings(ini, QSettings.Format.IniFormat)
    return QSettings(ORG, APP)


ICON_PATH = Path(__file__).resolve().parent / "ui" / "assets" / "voxmidi.ico"


def app_icon():
    """The VoxMIDI icon (tools/make_icon.py draws it); an empty icon if the file is missing."""
    from PyQt6.QtGui import QIcon
    return QIcon(str(ICON_PATH)) if ICON_PATH.is_file() else QIcon()


def set_windows_app_id() -> None:
    """Without an AppUserModelID, Windows shows a source run under python.exe's icon in the taskbar."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VoxMIDI.VoxMIDI")
    except Exception:
        log.debug("could not set the AppUserModelID", exc_info=True)


def setup_logging() -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    # (a frozen app already has the file log; its stderr is the console log, so a stream handler only duplicates)
    # (exact type: file handlers and pytest's capture handlers are StreamHandler subclasses too)
    if (not is_frozen() and sys.stderr is not None
            and not any(type(h) is logging.StreamHandler for h in root.handlers)):
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)
    try:
        base = user_data_dir()
        base.mkdir(parents=True, exist_ok=True)
        path = os.path.abspath(base / "voxmidi.log")
        if not any(isinstance(h, logging.FileHandler) and os.path.abspath(h.baseFilename) == path
                   for h in root.handlers):
            fh = logging.handlers.RotatingFileHandler(path, maxBytes=256 * 1024, backupCount=2,
                                                      encoding="utf-8")
            fh.setFormatter(fmt)
            root.addHandler(fh)
    except Exception:
        log.warning("file logging unavailable", exc_info=True)


def apply_dark_theme(app: QApplication) -> None:
    apply_saved_theme(app, "Dark")


def apply_saved_theme(app: QApplication, name: str | None = None, preset: str | None = None,
                      settings: QSettings | None = None) -> str:
    """Apply the theme named `name` and the colour preset `preset`, or the ones saved in the settings
    (default Dark + Scarlet; the preset is the QSettings key "accent")."""
    from .ui.theme import DEFAULT_PRESET, DEFAULT_THEME, PRESET_KEY, apply_theme
    s = None
    if name is None or preset is None:
        try:
            s = settings if settings is not None else app_settings()
        except Exception:
            s = None
    if name is None:
        try:
            name = str(s.value("theme", DEFAULT_THEME, type=str))
        except Exception:
            name = DEFAULT_THEME
    if preset is None:
        try:
            preset = str(s.value(PRESET_KEY, DEFAULT_PRESET, type=str))
        except Exception:
            preset = DEFAULT_PRESET
    return apply_theme(app, name, preset)


def read_ui_scale(settings: QSettings | None = None) -> int:
    """The saved GUI scale in percent (100-200)."""
    try:
        s = settings if settings is not None else app_settings()
        return max(UI_SCALE_MIN, min(UI_SCALE_MAX, int(s.value("ui_scale", 100, type=int))))
    except Exception:
        return 100


def apply_ui_scale_env(env=None, settings: QSettings | None = None) -> float:
    """Set Qt's scale factor from the saved GUI scale. Must run BEFORE QApplication is created.
    A QT_SCALE_FACTOR the user set themselves wins. Returns the factor that will be used."""
    env = os.environ if env is None else env
    if env.get("QT_SCALE_FACTOR"):
        try:
            return float(env["QT_SCALE_FACTOR"])
        except ValueError:
            return 1.0
    pct = read_ui_scale(settings)
    if pct != 100:
        env["QT_SCALE_FACTOR"] = f"{pct / 100.0:.2f}"
    return pct / 100.0


class _ErrorBridge(QObject):
    """Lets any thread hand an error message to the GUI thread."""
    message = pyqtSignal(str)


def install_excepthook(bridge: _ErrorBridge) -> None:
    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        log.error("uncaught exception:\n%s", text)
        try:
            bridge.message.emit(f"{exc_type.__name__}: {exc}")
        except Exception:
            pass

    sys.excepthook = hook

    def thread_hook(args):
        hook(args.exc_type, args.exc_value, args.exc_traceback)

    threading.excepthook = thread_hook


def run_self_check(report_path: Path | None = None, audio: bool = False) -> int:
    """`VoxMIDI.exe --self-check`: prove that a build can do its job without opening a window, an audio
    stream or a MIDI port. A windowed exe cannot print, so the results go to the log and to
    <user data>/logs/self-check.txt. Returns 0 when every step passed, 1 otherwise."""
    import importlib
    import time

    lines: list[str] = []
    failed: list[str] = []

    def step(name: str, fn) -> None:
        t0 = time.perf_counter()
        try:
            detail = fn()
            status = "ok"
        except Exception as e:                      # a failing step must not hide the later ones
            detail, status = f"{type(e).__name__}: {e}", "FAIL"
            failed.append(name)
            log.exception("self-check step %s failed", name)
        line = f"{status:4s} {name:<16s} {time.perf_counter() - t0:7.2f}s  {detail}"
        lines.append(line)
        log.info("self-check %s", line)

    def paths():
        import voxmidi
        return (f"frozen={is_frozen()} root={resource_root()} package={Path(voxmidi.__file__).parent} "
                f"numba_cache={os.environ.get('NUMBA_CACHE_DIR', '-')}")

    def imports():
        mods = ["numpy", "scipy.signal", "scipy.linalg", "scipy.io.wavfile", "numba", "llvmlite.binding",
                "mido", "mido.backends.rtmidi", "rtmidi", "sounddevice", "PyQt6.QtWidgets", "PyQt6.QtGui",
                "voxmidi.ui.main_window"]
        for m in mods:
            importlib.import_module(m)
        return f"{len(mods)} modules"

    def qt_plugins():
        from PyQt6.QtCore import QLibraryInfo
        plugins = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
        if sys.platform == "darwin":
            need = [plugins / "platforms" / "libqcocoa.dylib"]
        elif sys.platform == "win32":
            need = [plugins / "platforms" / "qwindows.dll", plugins / "styles" / "qmodernwindowsstyle.dll"]
        else:
            need = [plugins / "platforms" / "libqxcb.so"]
        missing = [str(p) for p in need if not p.is_file()]
        if missing:
            raise FileNotFoundError("missing " + ", ".join(missing))
        return str(plugins)

    def scipy_calls():
        import numpy as np
        from scipy.linalg import solve_toeplitz
        from scipy.signal import firwin, lfilter, resample_poly
        x = np.sin(np.arange(960) / 10.0)
        y = resample_poly(x, 147, 160)
        h = firwin(33, 0.2)
        z = lfilter(h, [1.0], x)
        c = solve_toeplitz(np.array([2.0, 0.5, 0.1]), np.array([1.0, 2.0, 3.0]))
        if not (np.isfinite(y).all() and np.isfinite(z).all() and np.isfinite(c).all()):
            raise AssertionError("non-finite scipy result")
        return "resample_poly, firwin, lfilter, solve_toeplitz"

    def yin():
        import numpy as np
        from .dsp.yin import PitchDetector
        det = PitchDetector(48000)
        t = np.arange(det.history_len, dtype=np.float32) / 48000
        x = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
        r = det.detect(x)
        if abs(r.f0 - 220.0) > 2.2:
            raise AssertionError(f"YIN returned {r.f0:.2f} Hz for a 220 Hz tone")
        return f"220 Hz tone -> {r.f0:.2f} Hz"

    def kit():
        from .sounds.kit import KIT_DIR, KIT_SOUNDS, load_kit
        missing = [n for n in KIT_SOUNDS if not (KIT_DIR / f"{n}.wav").is_file()]
        if missing:
            raise FileNotFoundError(f"kit WAVs missing in {KIT_DIR}: {missing}")
        k = load_kit(44100)             # 44.1 kHz: also exercises scipy's resample_poly
        if len(k) != len(KIT_SOUNDS) or any(len(v) == 0 for v in k.values()):
            raise AssertionError("kit did not load completely")
        return f"{len(k)} sounds from {KIT_DIR}"

    def synth():
        from .sounds.engine import SoundEngine
        eng = SoundEngine(48000)        # loads the kit and compiles every synth kernel; opens no stream
        return f"kernels warm, bank={len(eng._bank)} samples"

    def devices():
        from .audio.devices import list_inputs
        from .midi.output import list_ports
        return f"{len(list_inputs())} audio inputs, {len(list_ports())} MIDI outputs (listed, none opened)"

    def live_audio():
        # --self-check-audio only: the real engine on the default microphone for 2 s (nothing is
        # recorded; MIDI goes to an in-memory port, never to loopMIDI)
        from .audio.engine import Engine
        from .midi.output import MidiOut, RecordingPort
        eng = Engine(midi=MidiOut(RecordingPort(), "self-check"))
        try:
            eng.start()
            time.sleep(2.0)
            st = eng.snapshot()
            if not st.running:
                raise AssertionError("engine stopped by itself")
            detail = (f"{st.hostapi} {st.samplerate} Hz, input buffer {st.stream_latency_ms:.1f} ms, "
                      f"analysis CPU {st.cpu_analysis_pct:.1f}%, hop max {st.hop_us_max:.0f} us, "
                      f"overruns {st.overruns}, xruns {st.xruns}, level {st.level_db:.0f} dB")
        finally:
            eng.stop()
        return detail

    checks = [("paths", paths), ("imports", imports), ("qt plugins", qt_plugins), ("scipy", scipy_calls),
              ("yin (numba)", yin), ("drum kit", kit), ("synth (numba)", synth), ("devices", devices)]
    if audio:
        checks.append(("live audio", live_audio))
    t0 = time.perf_counter()
    for name, fn in checks:
        step(name, fn)
    lines.append(f"{'PASS' if not failed else 'FAIL ' + ', '.join(failed)}  total {time.perf_counter() - t0:.2f}s")
    log.info("self-check %s", lines[-1])
    try:
        report = report_path or (user_data_dir() / "logs" / "self-check.txt")
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError:
        log.warning("could not write the self-check report", exc_info=True)
    if sys.stdout is not None:
        try:
            print("\n".join(lines))
        except (OSError, ValueError):  # broken pipe / closed stream: the report file has it
            pass
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    prepare_frozen_runtime()    # first: a windowed build has no stdout/stderr, and numba must see its cache dir
    setup_logging()
    if "--self-check" in argv[1:] or "--self-check-audio" in argv[1:]:
        return run_self_check(audio="--self-check-audio" in argv[1:])
    apply_ui_scale_env()    # QT_SCALE_FACTOR has to be in the environment before QApplication exists
    set_windows_app_id()    # before any window: the taskbar groups and shows the icon as VoxMIDI, not Python
    app = QApplication.instance() or QApplication(argv)
    app.setWindowIcon(app_icon())
    app.setApplicationName(APP)
    app.setOrganizationName(ORG)
    apply_saved_theme(app)

    bridge = _ErrorBridge()
    install_excepthook(bridge)

    from .ui.main_window import MainWindow
    window = MainWindow(settings=app_settings())
    bridge.message.connect(window.show_error, Qt.ConnectionType.QueuedConnection)
    window.show()
    # First launch: the setup wizard. Later launches: the app is already in the state it was left in,
    # so the last profile is only offered when there is nothing saved to continue from.
    QTimer.singleShot(150, window.run_startup_tasks)
    try:
        code = app.exec()
    finally:
        try:
            window.engine.shutdown()  # idempotent; closeEvent normally did it already
        except Exception:
            log.exception("shutdown failed")
    return code


if __name__ == "__main__":
    sys.exit(main())
