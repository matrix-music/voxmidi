"""Packaging tests (no build is run): the PyInstaller spec ships what the app loads, the frozen-path helpers
work with and without a faked PyInstaller bundle, and a windowed process (stdout/stderr = None) survives
start-up and logging."""
from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import pytest

from voxmidi import app
from voxmidi.sounds.kit import KIT_DIR, KIT_SOUNDS

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "packaging" / "voxmidi.spec"


# -- the spec ------------------------------------------------------------------------------------------

def test_spec_ships_the_drum_kit():
    text = SPEC.read_text(encoding="utf-8")
    # the kit WAVs are collected from voxmidi/sounds/kit and land in voxmidi/sounds/kit of the bundle
    # (kit.py finds them through its own __file__, so the bundle path must mirror the package path)
    assert re.search(r'glob\("\*\.wav"\)', text)
    assert '"voxmidi" / "sounds" / "kit"' in text
    assert '"voxmidi/sounds/kit"' in text
    for name in KIT_SOUNDS:
        assert (KIT_DIR / f"{name}.wav").is_file(), f"{name}.wav missing from the source tree"


def test_spec_is_windowed_one_folder_with_the_runtime_pieces():
    text = SPEC.read_text(encoding="utf-8")
    assert "console=False" in text                      # no console window
    assert "COLLECT(" in text and "exclude_binaries=True" in text   # one-folder, not one-file
    assert "upx=False" in text
    for needle in ("mido.backends.rtmidi", "_sounddevice_data", "voxmidi_launcher.py"):
        assert needle in text
    assert (ROOT / "packaging" / "voxmidi_launcher.py").is_file()


def test_spec_keeps_what_the_app_imports():
    """Nothing the app actually uses may sit in the spec's exclude lists."""
    text = SPEC.read_text(encoding="utf-8")
    unused_qt = re.search(r"UNUSED_QT = \[(.*?)\]", text, re.S).group(1)
    for mod in ("QtCore", "QtGui", "QtWidgets"):
        assert f'"{mod}"' not in unused_qt
    excludes = re.search(r"excludes \+= \[(.*?)\]", text, re.S).group(1)
    for mod in ("numpy", "scipy", "numba", "llvmlite", "mido", "rtmidi", "sounddevice", "unittest", "json"):
        assert f'"{mod}"' not in excludes


def test_build_script_keeps_everything_on_d():
    ps1 = (ROOT / "tools" / "build_exe.ps1").read_text(encoding="utf-8")
    assert "PYINSTALLER_CONFIG_DIR" in ps1 and r"build\pyinstaller_cache" in ps1
    assert "voxmidi.spec" in ps1 and "--workpath" in ps1 and "--distpath" in ps1
    assert "--self-check" in ps1


def test_project_metadata():
    py = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r"\[project\.optional-dependencies\][^\[]*build\s*=\s*\[[^\]]*pyinstaller", py, re.S)
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert "build/" in ignore and "dist/" in ignore


# -- frozen-path helpers -------------------------------------------------------------------------------

def test_resource_path_from_source():
    assert not app.is_frozen()
    assert app.resource_root() == ROOT
    assert app.resource_path("voxmidi", "sounds", "kit", "kick.wav") == KIT_DIR / "kick.wav"
    assert app.resource_path("voxmidi", "sounds", "kit", "kick.wav").is_file()


def test_resource_path_frozen(monkeypatch, tmp_path):
    kit = tmp_path / "voxmidi" / "sounds" / "kit"
    kit.mkdir(parents=True)
    (kit / "kick.wav").write_bytes(b"RIFF")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert app.is_frozen()
    assert app.resource_root() == tmp_path
    assert app.resource_path("voxmidi", "sounds", "kit", "kick.wav") == kit / "kick.wav"
    assert app.resource_path("voxmidi", "sounds", "kit", "kick.wav").is_file()


def test_resource_root_frozen_without_meipass_uses_exe_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "VoxMIDI.exe"))
    assert app.resource_root() == tmp_path.resolve()


def test_user_data_dir(tmp_path):
    assert app.user_data_dir({"LOCALAPPDATA": str(tmp_path)}) == tmp_path / "VoxMIDI"
    assert app.user_data_dir({}) == Path.home() / "VoxMIDI"


# -- windowed process: stdout/stderr None ----------------------------------------------------------------

@pytest.fixture
def no_stdio(monkeypatch, tmp_path):
    """A windowed process: no stdout/stderr, with the user-data folder in tmp_path. Nothing global is touched:
    the OS-level fds and faulthandler are replaced by recorders."""
    calls = {"dup2": [], "faulthandler": []}
    monkeypatch.setattr(app.faulthandler, "enable", lambda **kw: calls["faulthandler"].append(kw))
    env = {"LOCALAPPDATA": str(tmp_path)}

    def windowed():
        # (pytest swaps sys.stdout/stderr at every phase boundary, so this has to run inside the test body)
        monkeypatch.setattr(sys, "stdout", None)
        monkeypatch.setattr(sys, "stderr", None)

    return env, calls, windowed


def test_prepare_runtime_survives_none_streams(no_stdio, tmp_path):
    env, calls, windowed = no_stdio
    windowed()
    done = app.prepare_frozen_runtime(env, dup2=lambda src, dst: calls["dup2"].append(dst))
    try:
        assert sys.stdout is not None and sys.stderr is not None
        print("hello from a windowed process")                      # must not raise
        sys.stderr.write("and stderr\n")
        sys.stdout.flush()
        log_file = Path(done["console_log"])
        assert log_file == tmp_path / "VoxMIDI" / "logs" / "console.log"
        text = log_file.read_text(encoding="utf-8")
        assert "hello from a windowed process" in text and "and stderr" in text
        assert sorted(calls["dup2"]) == [1, 2]                       # child processes get live fds too
        assert calls["faulthandler"] and calls["faulthandler"][0]["file"] is sys.stdout
        assert "NUMBA_CACHE_DIR" not in env                          # not frozen: numba keeps its default
    finally:
        sys.stdout.close()


def test_prepare_runtime_falls_back_to_devnull(no_stdio, tmp_path):
    env, _, windowed = no_stdio
    windowed()
    (tmp_path / "VoxMIDI").write_text("a file where the folder should be")
    done = app.prepare_frozen_runtime(env)
    try:
        assert done["console_log"] == app.os.devnull
        print("still fine")
        sys.stderr.write("still fine\n")
    finally:
        sys.stdout.close()


def test_prepare_runtime_frozen_sets_numba_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(app.faulthandler, "enable", lambda **kw: None)
    env = {"LOCALAPPDATA": str(tmp_path)}
    done = app.prepare_frozen_runtime(env, dup2=lambda src, dst: None)
    expected = tmp_path / "VoxMIDI" / "numba_cache"
    assert Path(env["NUMBA_CACHE_DIR"]) == expected and expected.is_dir()
    assert done["numba_cache"] == str(expected)
    assert sys.stdout is not None                                     # existing streams are left alone


def test_prepare_runtime_respects_a_user_numba_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(app.faulthandler, "enable", lambda **kw: None)
    env = {"LOCALAPPDATA": str(tmp_path), "NUMBA_CACHE_DIR": str(tmp_path / "mine")}
    app.prepare_frozen_runtime(env)
    assert env["NUMBA_CACHE_DIR"] == str(tmp_path / "mine")


def test_prepare_runtime_is_a_no_op_from_source(tmp_path):
    """A normal run keeps its streams and numba's default cache."""
    out, err = sys.stdout, sys.stderr
    env = {"LOCALAPPDATA": str(tmp_path)}
    assert app.prepare_frozen_runtime(env) == {}
    assert sys.stdout is out and sys.stderr is err
    assert not (tmp_path / "VoxMIDI").exists()


@pytest.fixture
def clean_root_logger():
    root = logging.getLogger()
    before, level = list(root.handlers), root.level
    yield root
    for h in list(root.handlers):
        if h not in before:
            root.removeHandler(h)
            h.close()
    root.setLevel(level)


def test_setup_logging_with_none_stderr(monkeypatch, tmp_path, clean_root_logger):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(clean_root_logger, "handlers",
                        [h for h in clean_root_logger.handlers if type(h) is not logging.StreamHandler])
    app.setup_logging()
    assert not any(type(h) is logging.StreamHandler for h in clean_root_logger.handlers)
    logging.getLogger("voxmidi").error("logging with no stderr must not raise")
    for h in clean_root_logger.handlers:
        h.flush()
    assert "must not raise" in (tmp_path / "VoxMIDI" / "voxmidi.log").read_text(encoding="utf-8")


def test_setup_logging_frozen_uses_the_file_only(monkeypatch, tmp_path, clean_root_logger):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(clean_root_logger, "handlers",
                        [h for h in clean_root_logger.handlers if type(h) is not logging.StreamHandler])
    app.setup_logging()
    assert not any(type(h) is logging.StreamHandler for h in clean_root_logger.handlers)
    assert any(isinstance(h, logging.FileHandler) for h in clean_root_logger.handlers)


# -- --self-check ---------------------------------------------------------------------------------------

def test_self_check_passes_from_source(monkeypatch, tmp_path):
    """The same checks the frozen exe runs: numba kernels, YIN on a tone, kit, listing (not opening) devices."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    report = tmp_path / "self-check.txt"
    assert app.run_self_check(report) == 0
    text = report.read_text(encoding="utf-8")
    assert "PASS" in text and "FAIL" not in text
    for step in ("scipy", "yin (numba)", "drum kit", "synth (numba)", "devices", "qt plugins"):
        assert step in text


def test_self_check_flag_is_routed_by_main(monkeypatch):
    calls = []
    monkeypatch.setattr(app, "run_self_check", lambda audio=False: calls.append(audio) or 7)
    monkeypatch.setattr(app, "setup_logging", lambda: None)
    assert app.main(["VoxMIDI.exe", "--self-check"]) == 7
    assert app.main(["VoxMIDI.exe", "--self-check-audio"]) == 7
    assert calls == [False, True]  # live audio only when asked for


# ------------------------------------------------------------------ app icon

def test_icon_file_has_every_size_windows_asks_for():
    import struct
    data = app.ICON_PATH.read_bytes()
    reserved, kind, count = struct.unpack_from("<HHH", data, 0)
    assert (reserved, kind) == (0, 1)
    sizes = sorted((struct.unpack_from("<B", data, 6 + 16 * i)[0] or 256) for i in range(count))
    assert {16, 24, 32, 48, 256} <= set(sizes)


def test_app_icon_loads_and_the_exe_build_embeds_it(qapp_for_icon):
    icon = app.app_icon()
    assert not icon.isNull() and icon.availableSizes()
    spec = (ROOT / "packaging" / "voxmidi.spec").read_text(encoding="utf-8")
    assert 'icon=str(ROOT / "voxmidi" / "ui" / "assets" / "voxmidi.ico")' in spec
    assert '"voxmidi/ui/assets"' in spec          # shipped for the window icon too


@pytest.fixture
def qapp_for_icon():
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])
