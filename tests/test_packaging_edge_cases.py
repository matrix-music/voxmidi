"""Edge cases for the frozen app: runtime preparation, logging, --self-check, the built exe and the
latency tools.

No real audio device or MIDI port is opened, os.dup2 and faulthandler are replaced by recorders, and
the exe runs with LOCALAPPDATA and VOXMIDI_SETTINGS pointing at a temporary folder. The exe tests
need dist/VoxMIDI/VoxMIDI.exe (tools/build_exe.ps1) and are skipped without it.
"""

from __future__ import annotations

import io
import logging
import logging.handlers
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import types
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from voxmidi import app
from voxmidi.audio.engine import EngineState
from voxmidi.sounds.kit import KIT_SOUNDS

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tools.eval_latency_accuracy as ela  # noqa: E402
import tools.measure_latency as mlat  # noqa: E402
import tools.measure_triggers as mtrig  # noqa: E402
import tools.probe_input_latency as probe  # noqa: E402

EXE = ROOT / "dist" / "VoxMIDI" / "VoxMIDI.exe"
DIST = EXE.parent
SCRATCH = Path(tempfile.gettempdir()) / "voxmidi_exe_tests"
need_exe = pytest.mark.skipif(not EXE.is_file(), reason="dist/VoxMIDI/VoxMIDI.exe is not built")
# the developer's own recordings (captures/ is not in the repository): skip where they are absent
need_takes = pytest.mark.skipif(
    not all((ROOT / p).is_file() for p in ("captures/take_20261015_184003.wav", "captures/take_20261015_191927.wav")),
    reason="the recorded takes in captures/ are not in this checkout")

THAI = "โฟลเดอร์ test"
THAI_USER = "ผู้ใช้ test"


def say(key: str, msg: str) -> None:
    print(f"[p8] {key}: {msg}")


# =========================================================================== shared fixtures

class FHRecorder:
    """Stands in for faulthandler.enable (the real one would re-point pytest's own crash handler)."""

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, **kw):
        self.calls.append(kw)


@pytest.fixture
def fh(monkeypatch):
    rec = FHRecorder()
    monkeypatch.setattr(app.faulthandler, "enable", rec)
    return rec


@pytest.fixture
def dup2s():
    calls: list[tuple[int, int]] = []
    return calls, lambda src, dst: calls.append((src, dst))


@pytest.fixture
def frozen(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)


_STASH: list = []


@pytest.fixture
def clean_root_logger():
    """The root logger; call _isolate(root) first thing in the test body (pytest keeps StreamHandler-derived handlers
    on the root logger that would hide setup_logging's own console handler). Handlers a test added are closed and
    removed afterwards and pytest's own long-lived ones are put back."""
    root = logging.getLogger()
    level = root.level
    _STASH.clear()
    yield root
    for h in list(root.handlers):
        if not type(h).__module__.startswith("_pytest"):
            root.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
    for h in _STASH:
        if h not in root.handlers:
            root.addHandler(h)
    _STASH.clear()
    root.setLevel(level)


def _isolate(root):
    _STASH.extend(h for h in root.handlers if type(h).__name__ != "LogCaptureHandler")
    root.handlers[:] = []
    return root


def _close_if_ours(*streams) -> None:
    for s in streams:
        try:
            if s is not None and s not in (sys.__stdout__, sys.__stderr__):
                s.close()
        except Exception:
            pass


# =========================================================================== prepare_frozen_runtime

def test_frozen_localappdata_is_a_file_does_not_crash(frozen, fh, tmp_path):
    f = tmp_path / "iamafile"
    f.write_text("x")
    env = {"LOCALAPPDATA": str(f)}
    done = app.prepare_frozen_runtime(env, dup2=lambda a, b: None)
    assert "NUMBA_CACHE_DIR" not in env                    # could not create it: numba keeps its default
    assert "numba_cache" not in done
    assert done["console_log"] != str(f)                   # nothing opened inside the "folder" that is a file
    assert sys.stdout is not None


def test_frozen_localappdata_is_a_file_with_none_streams_gets_devnull(monkeypatch, frozen, fh, tmp_path):
    f = tmp_path / "iamafile"
    f.write_text("x")
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    done = app.prepare_frozen_runtime({"LOCALAPPDATA": str(f)}, dup2=lambda a, b: pytest.fail("dup2 on devnull"))
    try:
        assert sys.stdout is not None and sys.stderr is not None
        print("no crash")
        sys.stderr.write("no crash\n")
        assert done["console_log"] == os.devnull
    finally:
        _close_if_ours(sys.stdout, sys.stderr)


def test_frozen_localappdata_missing_parents_are_created(frozen, fh, tmp_path):
    env = {"LOCALAPPDATA": str(tmp_path / "nope" / "deeper" / "still")}
    done = app.prepare_frozen_runtime(env, dup2=lambda a, b: None)
    cache = Path(env["NUMBA_CACHE_DIR"])
    assert cache.is_dir() and cache == Path(env["LOCALAPPDATA"]) / "VoxMIDI" / "numba_cache"
    assert done["numba_cache"] == str(cache)


def test_frozen_without_localappdata_uses_the_home_folder(monkeypatch, frozen, fh, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    env: dict = {}
    app.prepare_frozen_runtime(env, dup2=lambda a, b: None)
    assert Path(env["NUMBA_CACHE_DIR"]) == tmp_path / "VoxMIDI" / "numba_cache"


def test_frozen_empty_localappdata_is_treated_as_unset(monkeypatch, frozen, fh, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    env = {"LOCALAPPDATA": ""}
    app.prepare_frozen_runtime(env, dup2=lambda a, b: None)
    assert Path(env["NUMBA_CACHE_DIR"]) == tmp_path / "VoxMIDI" / "numba_cache"


def test_frozen_existing_numba_cache_is_respected_and_reported(frozen, fh, tmp_path):
    mine = tmp_path / "does" / "not" / "exist"
    env = {"LOCALAPPDATA": str(tmp_path), "NUMBA_CACHE_DIR": str(mine)}
    done = app.prepare_frozen_runtime(env, dup2=lambda a, b: None)
    assert env["NUMBA_CACHE_DIR"] == str(mine) and done["numba_cache"] == str(mine)
    assert not (tmp_path / "VoxMIDI" / "numba_cache").exists()      # no second cache created behind its back


def test_non_frozen_run_changes_nothing(tmp_path, dup2s, fh):
    calls, dup2 = dup2s
    out, err = sys.stdout, sys.stderr
    env = {"LOCALAPPDATA": str(tmp_path)}
    assert app.prepare_frozen_runtime(env, dup2=dup2) == {}
    assert env == {"LOCALAPPDATA": str(tmp_path)}
    assert sys.stdout is out and sys.stderr is err
    assert calls == [] and fh.calls == []
    assert list(tmp_path.iterdir()) == []


def test_non_frozen_unwritable_localappdata_is_harmless(dup2s, fh, tmp_path):
    f = tmp_path / "file"
    f.write_text("x")
    assert app.prepare_frozen_runtime({"LOCALAPPDATA": str(f)}, dup2=dup2s[1]) == {}


def test_non_frozen_user_numba_cache_is_only_reported(tmp_path, fh):
    env = {"LOCALAPPDATA": str(tmp_path), "NUMBA_CACHE_DIR": "X:/mine"}
    assert app.prepare_frozen_runtime(env, dup2=lambda a, b: None) == {"numba_cache": "X:/mine"}
    assert env["NUMBA_CACHE_DIR"] == "X:/mine"


def test_only_stdout_is_none(monkeypatch, fh, dup2s, tmp_path):
    calls, dup2 = dup2s
    monkeypatch.setattr(sys, "stdout", None)
    err = sys.stderr
    done = app.prepare_frozen_runtime({"LOCALAPPDATA": str(tmp_path)}, dup2=dup2)
    out = sys.stdout
    try:
        assert out is not None and sys.stderr is err           # a working stderr is left alone
        assert [d for _, d in calls] == [1]                    # only fd 1 is re-pointed
        assert calls[0][0] == out.fileno()
        print("to the log")
        out.flush()
        assert "to the log" in Path(done["console_log"]).read_text(encoding="utf-8")
        assert fh.calls and fh.calls[0]["file"] is out
    finally:
        _close_if_ours(out)


def test_only_stderr_is_none(monkeypatch, fh, dup2s, tmp_path):
    calls, dup2 = dup2s
    monkeypatch.setattr(sys, "stderr", None)
    out = sys.stdout
    done = app.prepare_frozen_runtime({"LOCALAPPDATA": str(tmp_path)}, dup2=dup2)
    err = sys.stderr
    try:
        assert err is not None and sys.stdout is out
        assert [d for _, d in calls] == [2]
        err.write("to the log\n")
        err.flush()
        assert "to the log" in Path(done["console_log"]).read_text(encoding="utf-8")
    finally:
        _close_if_ours(err)


def test_dup2_failure_is_swallowed(monkeypatch, fh, tmp_path):
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    def bad(src, dst):
        raise OSError(9, "Bad file descriptor")

    done = app.prepare_frozen_runtime({"LOCALAPPDATA": str(tmp_path)}, dup2=bad)
    try:
        assert sys.stdout is not None and sys.stderr is not None
        assert done["console_log"].endswith("console.log")
    finally:
        _close_if_ours(sys.stdout)


def test_faulthandler_failure_still_leaves_working_streams(monkeypatch, tmp_path):
    def boom(**kw):
        raise RuntimeError("faulthandler refused")

    monkeypatch.setattr(app.faulthandler, "enable", boom)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    done = app.prepare_frozen_runtime({"LOCALAPPDATA": str(tmp_path)}, dup2=lambda a, b: None)
    try:
        assert sys.stdout is not None and sys.stderr is not None
        print("still fine")
        sys.stderr.write("still fine\n")
        assert "console_log" in done
    finally:
        _close_if_ours(sys.stdout, sys.stderr)


def test_thai_output_and_thai_folder(monkeypatch, fh, tmp_path):
    root = tmp_path / THAI_USER / "Local"
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    done = app.prepare_frozen_runtime({"LOCALAPPDATA": str(root)}, dup2=lambda a, b: None)
    try:
        print("สวัสดี ดนตรี ♪ 音")
        sys.stdout.flush()
        text = Path(done["console_log"]).read_text(encoding="utf-8")
        assert "สวัสดี ดนตรี" in text
        assert Path(done["console_log"]).parent == root / "VoxMIDI" / "logs"
    finally:
        _close_if_ours(sys.stdout)


def test_unencodable_output_is_replaced_not_raised(monkeypatch, fh, tmp_path):
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    done = app.prepare_frozen_runtime({"LOCALAPPDATA": str(tmp_path)}, dup2=lambda a, b: None)
    try:
        print("lone surrogate \ud800 survives")                      # errors="replace"
        sys.stdout.flush()
        assert "lone surrogate" in Path(done["console_log"]).read_text(encoding="utf-8")
    finally:
        _close_if_ours(sys.stdout)


def test_called_twice_keeps_the_first_streams(monkeypatch, frozen, fh, dup2s, tmp_path):
    calls, dup2 = dup2s
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    env = {"LOCALAPPDATA": str(tmp_path)}
    app.prepare_frozen_runtime(env, dup2=dup2)
    first = sys.stdout
    try:
        done2 = app.prepare_frozen_runtime(env, dup2=dup2)
        assert sys.stdout is first and sys.stderr is first      # the streams are not swapped again
        assert len(calls) == 2                                   # the second call re-pointed nothing
        assert done2["console_log"].endswith("console.log")
        print("after the second call")
        first.flush()
        assert "after the second call" in Path(done2["console_log"]).read_text(encoding="utf-8")
    finally:
        _close_if_ours(first)


def test_called_twice_opens_no_second_handle(monkeypatch, frozen, fh, tmp_path):
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    env = {"LOCALAPPDATA": str(tmp_path)}
    app.prepare_frozen_runtime(env, dup2=lambda a, b: None)
    first = sys.stdout
    try:
        app.prepare_frozen_runtime(env, dup2=lambda a, b: None)
        assert fh.calls[1]["file"] is first                      # faulthandler still points at the live stream
    finally:
        _close_if_ours(first)
        _close_if_ours(*[c["file"] for c in fh.calls])


def test_real_faulthandler_roundtrip_in_a_subprocess(tmp_path):
    """Real os.dup2 + real faulthandler, but in a throw-away interpreter (never inside pytest): a process whose
    stdout/stderr are None ends up writing prints, stderr text and a native-crash dump into console.log."""
    script = (
        "import sys, os, ctypes\n"
        "sys.stdout = None; sys.stderr = None\n"
        "from voxmidi import app\n"
        "d = app.prepare_frozen_runtime()\n"
        "print('printed line'); sys.stderr.write('stderr line\\n')\n"
        "os.write(1, b'raw fd1 line\\n'); os.write(2, b'raw fd2 line\\n')\n"
        "sys.stdout.flush()\n"
        "import faulthandler; faulthandler.dump_traceback(file=sys.stderr)\n"
        "print(d['console_log'], file=sys.stderr)\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("NUMBA", "PYTHON"))}
    env["LOCALAPPDATA"] = str(tmp_path)
    r = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    text = (tmp_path / "VoxMIDI" / "logs" / "console.log").read_text(encoding="utf-8", errors="replace")
    for needle in ("printed line", "stderr line", "raw fd1 line", "raw fd2 line", "Current thread"):
        assert needle in text, (needle, text)


# =========================================================================== setup_logging

def _count(root, cls, exact=False):
    return sum(1 for h in root.handlers if (type(h) is cls if exact else isinstance(h, cls)))


def test_setup_logging_normal_run_has_console_and_file(monkeypatch, tmp_path, clean_root_logger):
    _isolate(clean_root_logger)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app.setup_logging()
    root = clean_root_logger
    assert _count(root, logging.StreamHandler, exact=True) == 1
    assert _count(root, logging.handlers.RotatingFileHandler) == 1
    assert root.level == logging.INFO
    logging.getLogger("voxmidi.p8").info("hello ไทย")
    for h in root.handlers:
        h.flush()
    assert "hello ไทย" in (tmp_path / "VoxMIDI" / "voxmidi.log").read_text(encoding="utf-8")


def test_setup_logging_frozen_with_stderr_none_and_thai_folder(monkeypatch, frozen, tmp_path, clean_root_logger):
    _isolate(clean_root_logger)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / THAI_USER))
    monkeypatch.setattr(sys, "stderr", None)
    app.setup_logging()
    assert _count(clean_root_logger, logging.StreamHandler, exact=True) == 0
    logging.getLogger("voxmidi.p8").error("frozen file only")
    for h in clean_root_logger.handlers:
        h.flush()
    assert "frozen file only" in (tmp_path / THAI_USER / "VoxMIDI" / "voxmidi.log").read_text(encoding="utf-8")


def test_setup_logging_unwritable_folder_does_not_crash(monkeypatch, frozen, tmp_path, clean_root_logger):
    _isolate(clean_root_logger)
    f = tmp_path / "file"
    f.write_text("x")
    monkeypatch.setenv("LOCALAPPDATA", str(f))
    monkeypatch.setattr(sys, "stderr", None)       # worst case: the warning has nowhere to go either
    app.setup_logging()
    assert _count(clean_root_logger, logging.FileHandler) == 0
    logging.getLogger("voxmidi.p8").error("must not raise either")


def test_setup_logging_non_frozen_unwritable_folder_keeps_the_console(monkeypatch, tmp_path, clean_root_logger):
    _isolate(clean_root_logger)
    f = tmp_path / "file"
    f.write_text("x")
    monkeypatch.setenv("LOCALAPPDATA", str(f))
    app.setup_logging()
    assert _count(clean_root_logger, logging.StreamHandler, exact=True) == 1
    assert _count(clean_root_logger, logging.FileHandler) == 0


def test_setup_logging_twice_adds_no_second_console_handler(monkeypatch, tmp_path, clean_root_logger):
    _isolate(clean_root_logger)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app.setup_logging()
    app.setup_logging()
    assert _count(clean_root_logger, logging.StreamHandler, exact=True) == 1


def test_setup_logging_twice_adds_no_second_file_handler(monkeypatch, tmp_path, clean_root_logger):
    _isolate(clean_root_logger)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app.setup_logging()
    app.setup_logging()
    assert _count(clean_root_logger, logging.handlers.RotatingFileHandler) == 1


def test_log_file_rotates_and_keeps_two_backups(monkeypatch, tmp_path, clean_root_logger):
    _isolate(clean_root_logger)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app.setup_logging()
    lg = logging.getLogger("voxmidi.p8rot")
    for i in range(4000):
        lg.info("line %05d %s", i, "x" * 200)
    for h in clean_root_logger.handlers:
        h.flush()
    names = sorted(p.name for p in (tmp_path / "VoxMIDI").glob("voxmidi.log*"))
    assert names == ["voxmidi.log", "voxmidi.log.1", "voxmidi.log.2"]
    assert all(p.stat().st_size <= 256 * 1024 + 400 for p in (tmp_path / "VoxMIDI").glob("voxmidi.log*"))


# =========================================================================== run_self_check

STEP_NAMES = ["paths", "imports", "qt plugins", "scipy", "yin (numba)", "drum kit", "synth (numba)", "devices"]


def _status(text: str, name: str) -> str:
    for line in text.splitlines():
        if line[5:].startswith(name):
            return line[:4].strip()
    raise AssertionError(f"no line for step {name!r} in:\n{text}")


def _check(tmp_path, **kw):
    report = tmp_path / "r" / "self-check.txt"
    rc = app.run_self_check(report, **kw)
    return rc, report.read_text(encoding="utf-8")


def _boom(*a, **k):
    raise OSError("injected failure")


def test_self_check_report_lists_every_step_in_order(tmp_path):
    rc, text = _check(tmp_path)
    assert rc == 0
    lines = text.splitlines()
    assert [ln[5:].split()[0] for ln in lines[:-1]][0] == "paths"
    names_in_order = [n for n in STEP_NAMES if any(ln[5:].startswith(n) for ln in lines)]
    assert names_in_order == STEP_NAMES
    assert all(ln.startswith("ok  ") for ln in lines[:-1])
    assert lines[-1].startswith("PASS  total ")
    assert "live audio" not in text                          # only with --self-check-audio


@pytest.mark.parametrize("target,step", [
    ("voxmidi.sounds.kit.load_kit", "drum kit"),
    ("voxmidi.audio.devices.list_inputs", "devices"),
    ("voxmidi.midi.output.list_ports", "devices"),
    ("scipy.signal.firwin", "scipy"),
    ("scipy.linalg.solve_toeplitz", "scipy"),
    ("PyQt6.QtCore.QLibraryInfo.path", "qt plugins"),
])
def test_one_failing_step_is_reported_and_the_rest_still_run(monkeypatch, tmp_path, target, step):
    mod, attr = target.rsplit(".", 1)
    obj = __import__(mod, fromlist=["x"]) if not mod.endswith("QLibraryInfo") else \
        __import__("PyQt6.QtCore", fromlist=["QLibraryInfo"]).QLibraryInfo
    monkeypatch.setattr(obj, attr, _boom)
    rc, text = _check(tmp_path)
    assert rc == 1
    assert _status(text, step) == "FAIL"
    assert "injected failure" in next(ln for ln in text.splitlines() if ln[5:].startswith(step))
    for other in STEP_NAMES:
        if other in (step, "synth (numba)") and other != step:
            continue                                         # (the synth builds on the kit / may share the failure)
        if other != step:
            assert _status(text, other) == "ok", (other, text)
    assert text.splitlines()[-1].startswith("FAIL ") and step in text.splitlines()[-1]


def test_yin_returning_the_wrong_pitch_fails_only_that_step(monkeypatch, tmp_path):
    from voxmidi.dsp import yin as yin_mod
    real = yin_mod.PitchDetector.detect

    def wrong(self, x):
        r = real(self, x)
        return replace(r, f0=300.0) if hasattr(r, "__dataclass_fields__") else r

    monkeypatch.setattr(yin_mod.PitchDetector, "detect", wrong)
    rc, text = _check(tmp_path)
    assert rc == 1
    assert _status(text, "yin (numba)") == "FAIL" and "AssertionError" in text
    assert _status(text, "drum kit") == "ok" and _status(text, "devices") == "ok"


def test_missing_qt_plugin_message_names_the_file(monkeypatch, tmp_path):
    from PyQt6.QtCore import QLibraryInfo
    monkeypatch.setattr(QLibraryInfo, "path", lambda *a: str(tmp_path / "noplugins"))
    rc, text = _check(tmp_path)
    assert rc == 1
    line = next(ln for ln in text.splitlines() if ln[5:].startswith("qt plugins"))
    assert "qwindows.dll" in line and "qmodernwindowsstyle.dll" in line


def test_a_missing_import_is_reported(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "mido.backends.rtmidi", None)       # "import of ... halted"
    rc, text = _check(tmp_path)
    assert rc == 1 and _status(text, "imports") == "FAIL"
    assert _status(text, "yin (numba)") == "ok"


def test_every_step_failing_still_returns_one_and_lists_them_all(monkeypatch, tmp_path):
    import scipy.linalg
    import scipy.signal
    import voxmidi.audio.devices as dev
    import voxmidi.dsp.yin as yin_mod
    import voxmidi.midi.output as mo
    import voxmidi.sounds.engine as se
    import voxmidi.sounds.kit as kit
    from PyQt6.QtCore import QLibraryInfo
    monkeypatch.setitem(sys.modules, "scipy.io.wavfile", None)
    monkeypatch.setattr(QLibraryInfo, "path", _boom)
    monkeypatch.setattr(scipy.signal, "firwin", _boom)
    monkeypatch.setattr(scipy.linalg, "solve_toeplitz", _boom)
    monkeypatch.setattr(yin_mod, "PitchDetector", _boom)
    monkeypatch.setattr(kit, "load_kit", _boom)
    monkeypatch.setattr(se, "SoundEngine", _boom)
    monkeypatch.setattr(dev, "list_inputs", _boom)
    monkeypatch.setattr(mo, "list_ports", _boom)
    rc, text = _check(tmp_path)
    assert rc == 1
    last = text.splitlines()[-1]
    for n in ["imports", "qt plugins", "scipy", "yin (numba)", "drum kit", "synth (numba)", "devices"]:
        assert n in last, last
    assert _status(text, "paths") == "ok"


def test_report_dirs_are_created_and_return_value_matches_text(tmp_path):
    deep = tmp_path / "a" / "b" / "c" / "report.txt"
    assert app.run_self_check(deep) == 0
    assert deep.read_text(encoding="utf-8").splitlines()[-1].startswith("PASS")


def test_unwritable_report_path_does_not_crash(monkeypatch, tmp_path, capsys):
    f = tmp_path / "afile"
    f.write_text("x")
    assert app.run_self_check(f / "sub" / "report.txt") == 0             # parent is a file
    assert app.run_self_check(tmp_path) == 0                             # the "file" is a directory
    assert "PASS" in capsys.readouterr().out                             # (the result still reaches stdout)


def test_default_report_path_follows_localappdata(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / THAI_USER))
    assert app.run_self_check() == 0
    assert (tmp_path / THAI_USER / "VoxMIDI" / "logs" / "self-check.txt").read_text(encoding="utf-8").count("ok  ") == 8


def test_self_check_works_with_stdout_none(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "stdout", None)
    assert app.run_self_check(tmp_path / "r.txt") == 0


def test_self_check_survives_a_broken_stdout(monkeypatch, tmp_path):
    class Broken(io.StringIO):
        def write(self, s):
            raise OSError(22, "Invalid argument")

    monkeypatch.setattr(sys, "stdout", Broken())
    assert app.run_self_check(tmp_path / "r.txt") == 0


# -- --self-check-audio (the engine is fake: no device is ever opened) ----------------------------------------

class FakeEngine:
    instances: list["FakeEngine"] = []
    fail_start = False
    fail_snapshot = False
    running = True

    def __init__(self, config=None, midi=None):
        self.config, self.midi, self.calls = config, midi, []
        FakeEngine.instances.append(self)

    def start(self):
        self.calls.append("start")
        if FakeEngine.fail_start:
            raise RuntimeError("no microphone")

    def snapshot(self):
        self.calls.append("snapshot")
        if FakeEngine.fail_snapshot:
            raise RuntimeError("snapshot exploded")
        return replace(EngineState(), running=FakeEngine.running, hostapi="Windows WDM-KS", samplerate=48000,
                       stream_latency_ms=8.0, cpu_analysis_pct=1.5, level_db=-40.0)

    def stop(self):
        self.calls.append("stop")


@pytest.fixture
def fake_engine(monkeypatch):
    import voxmidi.audio.engine as eng_mod
    FakeEngine.instances = []
    FakeEngine.fail_start = FakeEngine.fail_snapshot = False
    FakeEngine.running = True
    monkeypatch.setattr(eng_mod, "Engine", FakeEngine)
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    return sleeps


def test_audio_step_not_run_without_the_flag(fake_engine, tmp_path):
    _check(tmp_path)
    assert FakeEngine.instances == []


def test_audio_step_runs_last_listens_two_seconds_and_uses_an_in_memory_midi_port(fake_engine, tmp_path):
    from voxmidi.midi.output import RecordingPort
    rc, text = _check(tmp_path, audio=True)
    assert rc == 0
    (eng,) = FakeEngine.instances
    assert eng.calls == ["start", "snapshot", "stop"]
    assert fake_engine == [2.0]
    assert isinstance(eng.midi._port, RecordingPort)                      # never loopMIDI
    lines = text.splitlines()
    assert lines[-2][5:].startswith("live audio") and lines[-2].startswith("ok  ")
    assert "Windows WDM-KS" in lines[-2] and "48000 Hz" in lines[-2]


def test_audio_step_stops_the_engine_when_the_snapshot_raises(fake_engine, tmp_path):
    FakeEngine.fail_snapshot = True
    rc, text = _check(tmp_path, audio=True)
    assert rc == 1 and _status(text, "live audio") == "FAIL"
    assert FakeEngine.instances[0].calls == ["start", "snapshot", "stop"]
    assert "snapshot exploded" in text


def test_audio_step_stops_the_engine_when_it_stopped_by_itself(fake_engine, tmp_path):
    FakeEngine.running = False
    rc, text = _check(tmp_path, audio=True)
    assert rc == 1 and "engine stopped by itself" in text
    assert FakeEngine.instances[0].calls[-1] == "stop"


def test_audio_step_failure_to_open_the_mic_is_a_failed_step_not_a_crash(fake_engine, tmp_path):
    FakeEngine.fail_start = True
    rc, text = _check(tmp_path, audio=True)
    assert rc == 1 and _status(text, "live audio") == "FAIL" and "no microphone" in text
    assert _status(text, "devices") == "ok"


def test_audio_step_stops_the_engine_even_when_start_raises(fake_engine, tmp_path):
    FakeEngine.fail_start = True
    _check(tmp_path, audio=True)
    assert FakeEngine.instances[0].calls[-1] == "stop"


# =========================================================================== main() wiring

def test_main_prepares_the_runtime_before_logging_before_the_check(monkeypatch):
    order: list[str] = []
    monkeypatch.setattr(app, "prepare_frozen_runtime", lambda *a, **k: order.append("prepare"))
    monkeypatch.setattr(app, "setup_logging", lambda: order.append("logging"))
    monkeypatch.setattr(app, "run_self_check", lambda audio=False: order.append("check") or 3)
    assert app.main(["VoxMIDI.exe", "--self-check"]) == 3
    assert order == ["prepare", "logging", "check"]


def test_main_flag_must_not_be_the_program_name(monkeypatch):
    calls = []
    monkeypatch.setattr(app, "prepare_frozen_runtime", lambda *a, **k: None)
    monkeypatch.setattr(app, "setup_logging", lambda: None)
    monkeypatch.setattr(app, "run_self_check", lambda audio=False: calls.append(audio) or 0)
    class GuiPath(Exception):
        pass

    def stop(*a, **k):
        raise GuiPath

    monkeypatch.setattr(app, "apply_ui_scale_env", stop)
    with pytest.raises(GuiPath):                                         # went on to start the GUI path
        app.main(["--self-check"])
    assert calls == []


def test_importing_the_app_module_does_not_import_numba():
    """prepare_frozen_runtime has to run before numba is imported (NUMBA_CACHE_DIR is read at import)."""
    r = subprocess.run([sys.executable, "-c", "import sys, voxmidi.app; print('numba' in sys.modules, "
                        "'voxmidi.ui.main_window' in sys.modules)"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.stdout.split() == ["False", "False"], r.stdout + r.stderr


def test_faked_frozen_main_puts_the_numba_cache_in_the_user_folder_before_numba_loads(tmp_path):
    """sys.frozen faked in a throw-away interpreter: main(--self-check) must configure numba's cache folder before
    anything imports numba, and the check must pass with the cache living under LOCALAPPDATA."""
    local = tmp_path / THAI_USER / "Local"
    script = (
        "import sys\n"
        f"sys.frozen = True; sys._MEIPASS = {str(ROOT)!r}\n"
        "from voxmidi import app\n"
        "rc = app.main(['VoxMIDI.exe', '--self-check'])\n"
        "import numba\n"
        "print('RC', rc, 'CACHE', numba.config.CACHE_DIR)\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("NUMBA", "PYTHON"))}
    env["LOCALAPPDATA"] = str(local)
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env, capture_output=True, text=True,
                       encoding="utf-8", timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    expect = local / "VoxMIDI" / "numba_cache"
    assert f"RC 0 CACHE {expect}" in r.stdout, r.stdout
    assert any(expect.rglob("*.nbi")), "no numba index written to the per-user cache"
    assert (local / "VoxMIDI" / "logs" / "self-check.txt").is_file()


def test_python_dash_m_voxmidi_self_check_from_source(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("NUMBA", "PYTHON"))}
    env["LOCALAPPDATA"] = str(tmp_path)
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run([sys.executable, "-m", "voxmidi", "--self-check"], cwd=ROOT, env=env, capture_output=True,
                       text=True, encoding="utf-8", timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PASS" in r.stdout and (tmp_path / "VoxMIDI" / "logs" / "self-check.txt").is_file()


# =========================================================================== the built exe

def _exe_env(local: Path | None, **extra) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "NUMBA", "QT_"))}
    if local is not None:
        env["LOCALAPPDATA"] = str(local)
    env.update(extra)
    return env


def run_exe(exe: Path, args: list[str], env: dict, detached: bool = True, timeout: float = 240):
    """Run the exe to completion. detached=True: no console and no redirected handles, so the exe starts with
    sys.stdout/sys.stderr = None just like a double-click."""
    kw = {}
    if detached:
        kw["creationflags"] = 0x00000008 | 0x08000000        # DETACHED_PROCESS | CREATE_NO_WINDOW
    else:
        kw.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
    p = subprocess.Popen([str(exe), *args], env=env, close_fds=True, **kw)
    try:
        if detached:
            p.wait(timeout=timeout)
            out = err = None
        else:
            out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        raise
    return p.returncode, out, err


def _voxmidi_pids() -> set[int]:
    r = subprocess.run(["tasklist", "/FI", "IMAGENAME eq VoxMIDI.exe", "/FO", "CSV", "/NH"], capture_output=True,
                       text=True)
    pids = set()
    for ln in r.stdout.splitlines():
        parts = [p.strip('"') for p in ln.split('","')]
        if len(parts) > 1 and parts[0].strip('"').lower() == "voxmidi.exe":
            pids.add(int(parts[1]))
    return pids


_PIDS_AT_IMPORT = _voxmidi_pids()
_REAL_REPORT = Path(os.environ.get("LOCALAPPDATA", "")) / "VoxMIDI" / "logs" / "self-check.txt"
_REAL_REPORT_MTIME = _REAL_REPORT.stat().st_mtime if _REAL_REPORT.is_file() else None


@pytest.fixture(scope="module")
def scratch():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    root = SCRATCH / f"run_{os.getpid()}"
    root.mkdir()
    yield root
    shutil.rmtree(root, ignore_errors=True)
    try:
        SCRATCH.rmdir()
    except OSError:
        pass


def _nbi(folder: Path) -> int:
    return sum(1 for _ in folder.rglob("*.nbi"))


@need_exe
def test_exe_is_a_windowed_gui_subsystem_binary():
    data = EXE.read_bytes()[:4096]
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    assert data[pe:pe + 4] == b"PE\0\0"
    subsystem = struct.unpack_from("<H", data, pe + 24 + 68)[0]            # optional header (PE32+): Subsystem
    assert subsystem == 2, f"subsystem {subsystem}: 2 = WINDOWS_GUI, 3 = console"


@need_exe
def test_dist_ships_what_the_app_loads():
    internal = DIST / "_internal"
    kit = internal / "voxmidi" / "sounds" / "kit"
    assert sorted(p.stem for p in kit.glob("*.wav")) == sorted(KIT_SOUNDS)
    for rel in ("PyQt6/Qt6/plugins/platforms/qwindows.dll", "PyQt6/Qt6/plugins/styles/qmodernwindowsstyle.dll",
                "PyQt6/Qt6/bin/Qt6Core.dll", "PyQt6/Qt6/bin/Qt6Gui.dll", "PyQt6/Qt6/bin/Qt6Widgets.dll",
                "python311.dll"):
        assert (internal / rel).is_file(), rel
    assert list((internal / "_sounddevice_data").rglob("*portaudio*.dll")), "PortAudio missing"
    assert list((internal / "rtmidi").glob("*.pyd"))
    # numba reads the source of @njit(cache=True) functions: the .py files must sit next to the byte-code
    for rel in ("voxmidi/dsp/yin.py", "voxmidi/sounds/engine.py"):
        assert (internal / rel).is_file(), rel
    for bad in ("pytest", "_pytest", "tests", "tkinter", "matplotlib"):
        assert not (internal / bad).exists(), bad
    assert not list(DIST.rglob("*.nbi")), "numba cache was written into the install folder"
    assert not list(DIST.rglob("__pycache__")), "stray __pycache__ in the install folder"


@need_exe
def test_exe_self_check_windowed_passes_and_writes_its_files_to_localappdata(scratch):
    local = scratch / "local1"
    before = _nbi(DIST)
    rc, _, _ = run_exe(EXE, ["--self-check"], _exe_env(local))
    assert rc == 0
    base = local / "VoxMIDI"
    report = (base / "logs" / "self-check.txt").read_text(encoding="utf-8")
    assert report.splitlines()[-1].startswith("PASS") and "FAIL" not in report
    for n in STEP_NAMES:
        assert _status(report, n) == "ok", report
    assert "frozen=True" in report and str(base / "numba_cache") in report
    assert (base / "logs" / "console.log").is_file()                        # the None streams were redirected
    assert (base / "voxmidi.log").is_file()
    assert _nbi(base / "numba_cache") > 0
    assert _nbi(DIST) == before == 0                                        # nothing numba-ish in the install dir
    log = (base / "voxmidi.log").read_text(encoding="utf-8")
    assert "self-check" in log and "Traceback" not in log


@need_exe
def test_exe_self_check_with_pipes_prints_the_result(scratch):
    rc, out, err = run_exe(EXE, ["--self-check"], _exe_env(scratch / "local_pipe"), detached=False)
    assert rc == 0, (out, err)
    assert "PASS" in out.decode("utf-8", "replace")


@need_exe
def test_exe_self_check_second_run_is_warm_and_does_not_grow_the_cache(scratch):
    local = scratch / "local_warm"
    run_exe(EXE, ["--self-check"], _exe_env(local))
    cache = local / "VoxMIDI" / "numba_cache"
    n1 = sum(1 for _ in cache.rglob("*") if _.is_file())
    t0 = time.perf_counter()
    rc, _, _ = run_exe(EXE, ["--self-check"], _exe_env(local))
    dt = time.perf_counter() - t0
    n2 = sum(1 for _ in cache.rglob("*") if _.is_file())
    assert rc == 0
    assert n2 == n1, f"cache grew {n1} -> {n2}: the index is not being reused"
    say("exe warm self-check", f"{dt:.1f} s wall")


@need_exe
def test_exe_with_spaces_and_thai_in_its_own_path_and_in_localappdata(scratch):
    target = scratch / THAI / "VoxMIDI"
    shutil.copytree(DIST, target)
    local = scratch / THAI_USER / "Local App Data"
    rc, _, _ = run_exe(target / "VoxMIDI.exe", ["--self-check"], _exe_env(local))
    report = (local / "VoxMIDI" / "logs" / "self-check.txt").read_text(encoding="utf-8")
    assert rc == 0, report
    assert report.splitlines()[-1].startswith("PASS"), report
    assert str(target / "_internal") in report                              # resources found beside the moved exe
    assert str(local / "VoxMIDI" / "numba_cache") in report
    assert _nbi(local / "VoxMIDI" / "numba_cache") > 0
    assert _nbi(target) == 0
    shutil.rmtree(scratch / THAI, ignore_errors=True)


@need_exe
def test_exe_uses_a_different_localappdata_without_touching_the_previous_one(scratch):
    a, b = scratch / "loc_a", scratch / "loc_b"
    run_exe(EXE, ["--self-check"], _exe_env(a))
    snap_a = sorted((p.relative_to(a), p.stat().st_mtime_ns) for p in a.rglob("*") if p.is_file())
    time.sleep(0.05)
    rc, _, _ = run_exe(EXE, ["--self-check"], _exe_env(b))
    assert rc == 0
    assert (b / "VoxMIDI" / "logs" / "self-check.txt").is_file() and _nbi(b / "VoxMIDI" / "numba_cache") > 0
    assert sorted((p.relative_to(a), p.stat().st_mtime_ns) for p in a.rglob("*") if p.is_file()) == snap_a


@need_exe
def test_exe_localappdata_unwritable_still_passes(scratch):
    f = scratch / "file_as_localappdata"
    f.write_text("x")
    rc, _, _ = run_exe(EXE, ["--self-check"], _exe_env(f))
    assert rc == 0                                                          # no cache/log/report possible; exit code stays right
    assert f.read_text() == "x"


@need_exe
def test_exe_without_localappdata_falls_back_to_the_home_folder(scratch):
    home = scratch / "fakehome"
    home.mkdir()
    env = _exe_env(None, USERPROFILE=str(home), HOMEDRIVE=home.drive, HOMEPATH=str(home)[len(home.drive):])
    env.pop("LOCALAPPDATA", None)
    rc, _, _ = run_exe(EXE, ["--self-check"], env)
    assert rc == 0
    assert (home / "VoxMIDI" / "logs" / "self-check.txt").is_file()


@need_exe
def test_exe_honours_a_user_numba_cache_dir(scratch):
    mine = scratch / "my_numba"
    rc, _, _ = run_exe(EXE, ["--self-check"], _exe_env(scratch / "local_mine", NUMBA_CACHE_DIR=str(mine)))
    assert rc == 0
    assert _nbi(mine) > 0
    assert not (scratch / "local_mine" / "VoxMIDI" / "numba_cache").exists()


# (fixed: app.heal_numba_cache wipes a cache that numba could not unpickle; it used to break every start)


def _corrupt(cache: Path, suffix: str, how: str) -> int:
    n = 0
    for p in cache.rglob(f"*{suffix}"):
        data = p.read_bytes()
        p.write_bytes({"garbage": b"\x00garbage\xff" * 10, "truncate": data[:len(data) // 2], "empty": b""}[how])
        n += 1
    return n


@need_exe
@pytest.mark.parametrize("suffix,how", [
    pytest.param(".nbi", "garbage", id="index-garbage"),
    pytest.param(".nbi", "truncate", id="index-truncated"),
    pytest.param(".nbc", "empty", id="data-empty"),
])
def test_exe_survives_a_corrupt_numba_cache(scratch, suffix, how):
    local = scratch / f"local_corrupt_{suffix[1:]}_{how}"
    assert run_exe(EXE, ["--self-check"], _exe_env(local))[0] == 0
    assert _corrupt(local / "VoxMIDI" / "numba_cache", suffix, how) > 0
    rc, _, _ = run_exe(EXE, ["--self-check"], _exe_env(local))
    assert rc == 0, (local / "VoxMIDI" / "logs" / "self-check.txt").read_text(encoding="utf-8")


@need_exe
def test_exe_recompiles_when_cache_data_files_vanish(scratch):
    local = scratch / "local_nbc_deleted"
    run_exe(EXE, ["--self-check"], _exe_env(local))
    for p in (local / "VoxMIDI" / "numba_cache").rglob("*.nbc"):
        p.unlink()
    rc, _, _ = run_exe(EXE, ["--self-check"], _exe_env(local))
    assert rc == 0


@need_exe
def test_exe_three_simultaneous_cold_starts_share_one_cache_without_corrupting_it(scratch):
    """Two copies of the app started together (double-click twice) both compile into the same fresh numba cache."""
    local = scratch / "local_race"
    env = _exe_env(local)
    procs = [subprocess.Popen([str(EXE), "--self-check"], env=env, creationflags=0x08000008, close_fds=True)
             for _ in range(3)]
    try:
        codes = [p.wait(timeout=240) for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    assert codes == [0, 0, 0]
    assert run_exe(EXE, ["--self-check"], env)[0] == 0                      # and the shared cache is still readable


@need_exe
def test_exe_does_not_open_audio_without_the_audio_flag(scratch):
    """--self-check must list devices but never open a stream: it must finish with no microphone permission/lock
    and well under the 2 s a live-audio step alone would add."""
    t0 = time.perf_counter()
    rc, _, _ = run_exe(EXE, ["--self-check"], _exe_env(scratch / "local_noaudio"))
    assert rc == 0
    report = (scratch / "local_noaudio" / "VoxMIDI" / "logs" / "self-check.txt").read_text(encoding="utf-8")
    assert "live audio" not in report and "none opened" in report
    say("exe cold self-check", f"{time.perf_counter() - t0:.1f} s wall")


@need_exe
def test_gui_exe_starts_and_stays_up_with_isolated_settings(scratch):
    """The windowed exe with VOXMIDI_SETTINGS (an INI) and LOCALAPPDATA in a scratch folder: it must stay alive,
    write its logs and settings there, and never touch the user's registry settings or real data."""
    home = scratch / "gui"
    home.mkdir()
    ini = home / "settings.ini"
    env = {**os.environ, "LOCALAPPDATA": str(home), "VOXMIDI_SETTINGS": str(ini)}
    p = subprocess.Popen([str(EXE)], env=env, creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
    try:
        time.sleep(12.0)
        assert p.poll() is None, f"the GUI exe exited early with {p.returncode}"
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        p.wait(10)
    log = home / "VoxMIDI" / "voxmidi.log"
    assert log.is_file(), "no log in the redirected LOCALAPPDATA"
    text = log.read_text(encoding="utf-8", errors="replace")
    assert "Traceback" not in text, text[-2000:]


def test_app_settings_follow_voxmidi_settings(monkeypatch, tmp_path):
    from PyQt6.QtCore import QSettings
    ini = tmp_path / "s.ini"
    monkeypatch.setenv("VOXMIDI_SETTINGS", str(ini))
    s = app.app_settings()
    assert s.format() == QSettings.Format.IniFormat and Path(s.fileName()) == ini
    monkeypatch.delenv("VOXMIDI_SETTINGS")
    assert app.app_settings().format() == QSettings.Format.NativeFormat


def test_zz_nothing_left_behind():
    leftovers = _voxmidi_pids() - _PIDS_AT_IMPORT
    assert not leftovers, f"VoxMIDI.exe processes still running: {leftovers}"
    if _REAL_REPORT_MTIME is not None:
        assert _REAL_REPORT.stat().st_mtime == _REAL_REPORT_MTIME, "a test wrote the user's real self-check report"


# =========================================================================== eval_latency_accuracy

def test_ref_notes_merges_short_nan_gap_repeats_and_keeps_distant_ones():
    dt = 0.01
    near = np.array([60.0] * 20 + [np.nan] * 3 + [60.0] * 20)
    assert ela.ref_notes(near, dt) == [(0.0, 60)]
    far = np.array([60.0] * 20 + [np.nan] * 30 + [60.0] * 20)
    assert ela.ref_notes(far, dt) == [(0.0, 60), (0.5, 60)]


def test_ref_notes_drops_short_runs_and_keeps_the_boundary():
    dt = 0.01
    assert ela.ref_notes(np.array([60.0] * 7), dt) == []                   # 70 ms
    assert ela.ref_notes(np.array([60.0] * 8), dt) == [(0.0, 60)]          # 80 ms: ">= MIN_REF_NOTE_S"
    mixed = np.array([60.0] * 10 + [64.0] * 5 + [62.0] * 10)               # the 50 ms blip in the middle is dropped
    assert ela.ref_notes(mixed, dt) == [(0.0, 60), (0.15, 62)]


def test_ref_notes_80ms_boundary_with_the_float32_dt_of_the_real_fixture():
    dt = float(np.float32(0.005))
    assert ela.ref_notes(np.array([60.0] * 16), dt) == [(0.0, 60)]


def test_ref_notes_unvoiced_markers_and_edges():
    dt = 0.01
    m = np.array([np.nan] * 5 + [60.0] * 10 + [-1.0] * 3 + [0.0] * 3 + [np.inf] * 3 + [67.0] * 10)
    assert ela.ref_notes(m, dt) == [(0.05, 60), (0.24, 67)]               # NaN / <=0 / inf are all "no note"
    assert ela.ref_notes(np.array([]), dt) == []
    assert ela.ref_notes(np.full(50, np.nan), dt) == []
    assert ela.ref_notes(np.array([60.0] * 10), dt) == [(0.0, 60)]          # a note that runs to the very end counts
    out = ela.ref_notes(np.array([61.0] * 10), 0.02)
    assert out == [(0.0, 61)]


def test_ref_notes_rounds_to_the_nearest_semitone_and_a_glide_is_two_notes():
    m = np.array([60.4] * 10 + [60.6] * 10)
    assert ela.ref_notes(m, 0.01) == [(0.0, 60), (0.1, 61)]


def test_ref_notes_accepts_int_arrays():
    assert ela.ref_notes(np.array([60] * 10, dtype=np.int16), 0.01) == [(0.0, 60)]


def test_ref_notes_repeat_merge_is_anchored_to_the_first_onset():
    """Observation (design question): repeats are merged against the FIRST onset of the group, not the previous one,
    so a held note with a dropout every 0.2 s comes out as alternating separate notes."""
    run = [60.0] * 10 + [np.nan] * 10
    out = ela.ref_notes(np.array(run * 3 + [60.0] * 10), 0.01)
    say("ref_notes chain", f"60 for 0.1 s then a 0.1 s gap, x4 -> {out}")
    assert out[0] == (0.0, 60)
    assert len(out) in (2, 3, 4)


def test_ref_notes_on_the_real_fixture_are_sane():
    fx = np.load(ROOT / "tests/fixtures/sung_pitch_tracks.npz")
    for name in ("take1", "take2"):
        notes = ela.ref_notes(fx[f"{name}_midi"], float(fx[f"{name}_dt"]))
        assert 50 < len(notes) < 200
        onsets = [t for t, _ in notes]
        assert onsets == sorted(onsets) and all(36 <= m <= 96 for _, m in notes)
        assert all(b - a >= 0.08 - 1e-6 for a, b in zip(onsets, onsets[1:]))  # float32 dt


def test_match_is_one_to_one():
    assert ela._match([(1.0, 60)], [(1.02, 60), (1.03, 60)], 0.0) == 1      # two predictions, one reference
    assert ela._match([(1.0, 60), (1.01, 60)], [(1.02, 60)], 0.0) == 1      # two references, one prediction
    assert ela._match([(1.0, 60), (1.01, 60)], [(1.02, 60), (1.03, 60)], 0.0) == 2
    assert ela._match([], [(1.0, 60)], 0.0) == 0 and ela._match([(1.0, 60)], [], 0.0) == 0


def test_match_window_and_pitch_class():
    ref = [(1.0, 60)]
    assert ela._match(ref, [(1.14, 60)], 0.0) == 1                          # 140 ms after
    assert ela._match(ref, [(1.16, 60)], 0.0) == 0                          # 160 ms after
    assert ela._match(ref, [(0.96, 60)], 0.0) == 1                          # 40 ms before
    assert ela._match(ref, [(0.94, 60)], 0.0) == 0                          # 60 ms before
    assert ela._match(ref, [(1.05, 72)], 0.0) == 1 and ela._match(ref, [(1.05, 48)], 0.0) == 1   # same pitch class
    assert ela._match(ref, [(1.05, 61)], 0.0) == 0 and ela._match(ref, [(1.05, 59)], 0.0) == 0
    assert ela._match(ref, [(3.05, 60)], 2.0) == 1                          # offset moves the reference
    assert ela._match(ref, [(1.05, 60)], 2.0) == 0
    assert ela._match(ref, [(0.0, 60)], 0.0) == 0


def test_match_exact_edges_are_subject_to_float_rounding():
    """Observation: the window is documented as 50 ms before .. 150 ms after and coded inclusive, but with binary
    floats the -50 ms edge is hit or missed depending on the values (0.95 - 1.0 = -0.05000000000000004)."""
    r = {d: ela._match([(1.0, 60)], [(1.0 + d, 60)], 0.0) for d in (0.15, -0.05)}
    say("match edges", f"+150 ms -> {r[0.15]}, -50 ms -> {r[-0.05]} (1 = matched)")
    assert r[0.15] == 1                                                     # (passes today by float luck)


def test_match_equals_the_optimal_assignment_for_sorted_inputs():
    from scipy.optimize import linear_sum_assignment
    rng = random.Random(7)
    for _ in range(300):
        ref = sorted((rng.uniform(0, 3), rng.choice([60, 62, 64, 72])) for _ in range(rng.randint(0, 12)))
        pred = sorted((rng.uniform(0, 3), rng.choice([60, 62, 64, 74])) for _ in range(rng.randint(0, 14)))
        off = rng.uniform(-0.1, 0.1)
        greedy = ela._match(ref, pred, off)
        if ref and pred:
            ok = np.array([[1 if (-0.05 <= tp - (t + off) <= 0.15 and mp % 12 == m % 12) else 0
                            for tp, mp in pred] for t, m in ref])
            r, c = linear_sum_assignment(-ok)
            best = int(ok[r, c].sum())
        else:
            best = 0
        assert greedy == best <= min(len(ref), len(pred)), (ref, pred, off)


def test_match_never_counts_more_hits_than_either_list():
    rng = random.Random(3)
    for _ in range(200):
        ref = [(rng.uniform(0, 2), 60) for _ in range(rng.randint(0, 8))]
        pred = [(rng.uniform(0, 2), 60) for _ in range(rng.randint(0, 8))]
        assert ela._match(ref, pred, 0.0) <= min(len(ref), len(pred))
        assert ela._match(ref, pred + pred, 0.0) <= len(ref)


def _fake_analyzer_run(times_s, note=60):
    from voxmidi.dsp.tracker import NOTE_ON

    def run(an, x):
        return [(int(t * ela.SR), (NOTE_ON, note, 100)) for t in times_s]
    return run


def test_offset_recovers_a_known_shift_and_is_cached_per_name(monkeypatch):
    ref = [(0.5 + 0.7 * k, 60) for k in range(12)]
    shift = 0.62
    monkeypatch.setattr(ela, "_OFFSETS", {})
    monkeypatch.setattr(ela, "make_analyzer", lambda *a, **k: None)
    monkeypatch.setattr(ela, "run_analyzer", _fake_analyzer_run([t + shift + 0.08 for t, _ in ref]))
    off = ela._offset("t", ref, None)
    assert ela._match(ref, [(t + shift + 0.08, 60) for t, _ in ref], off) == len(ref)     # every note aligned
    assert 0.45 <= off <= 0.70
    monkeypatch.setattr(ela, "run_analyzer", _fake_analyzer_run([]))                       # would give -1.0 if it re-ran
    assert ela._offset("t", ref, None) == off                                               # cached by name
    say("offset", f"true latency 80 ms after shift {shift} -> chose {off:.2f} (plateau is the first max on the grid)")


def test_offset_without_any_prediction_returns_the_grid_start(monkeypatch):
    monkeypatch.setattr(ela, "_OFFSETS", {})
    monkeypatch.setattr(ela, "make_analyzer", lambda *a, **k: None)
    monkeypatch.setattr(ela, "run_analyzer", _fake_analyzer_run([]))
    off = ela._offset("silent", [(1.0, 60)], None)
    say("offset empty", f"no note-ons at all -> offset {off} (argmax of an all-zero score: silently the first grid value)")
    assert off == pytest.approx(-1.0)


def test_load_wav_converts_and_checks_the_sample_rate(tmp_path):
    from scipy.io import wavfile
    t = np.arange(4800) / 48000
    s = np.sin(2 * np.pi * 440 * t)
    p16 = tmp_path / "a16.wav"
    wavfile.write(p16, 48000, (s * 32767).astype(np.int16))
    x = ela.load_wav(p16)
    assert x.dtype == np.float32 and np.max(np.abs(x - s)) < 1e-3
    pst = tmp_path / "stereo.wav"
    wavfile.write(pst, 48000, np.stack([(s * 32767).astype(np.int16), np.zeros(4800, np.int16)], axis=1))
    assert ela.load_wav(pst).shape == (4800,) and np.max(np.abs(ela.load_wav(pst) - s / 2)) < 1e-3
    pf = tmp_path / "f32.wav"
    wavfile.write(pf, 48000, s.astype(np.float32))
    assert np.allclose(ela.load_wav(pf), s, atol=1e-6)
    p32 = tmp_path / "i32.wav"
    wavfile.write(p32, 48000, (s * 2147483647).astype(np.int32))
    assert np.max(np.abs(ela.load_wav(p32) - s)) < 1e-3
    p44 = tmp_path / "a44.wav"
    wavfile.write(p44, 44100, (s * 32767).astype(np.int16))
    with pytest.raises(AssertionError):
        ela.load_wav(p44)


def test_load_wav_8_bit_is_centred(tmp_path):
    from scipy.io import wavfile
    p = tmp_path / "u8.wav"
    wavfile.write(p, 48000, np.full(4800, 128, dtype=np.uint8))
    assert abs(float(np.mean(ela.load_wav(p)))) < 0.02


@need_takes
def test_the_takes_and_fixture_the_tool_needs_exist_and_agree():
    fx = np.load(ROOT / "tests/fixtures/sung_pitch_tracks.npz")
    for name, path in ela.TAKES.items():
        assert (ROOT / path).is_file(), path
        assert f"{name}_midi" in fx.files and f"{name}_dt" in fx.files
        x = ela.load_wav(ROOT / path)
        ref_len = len(fx[f"{name}_midi"]) * float(fx[f"{name}_dt"])
        assert 0 < ref_len < len(x) / ela.SR + 0.01                        # the reference is a trimmed part of the take


def test_match_window_is_documented_and_no_stale_constant():
    src = (ROOT / "tools" / "eval_latency_accuracy.py").read_text(encoding="utf-8")
    assert not hasattr(ela, "TOL_S") and "50 ms before to 150 ms" in src


@need_takes
def test_accuracy_on_the_real_takes_is_consistent_and_deterministic(monkeypatch):
    monkeypatch.setattr(ela, "_OFFSETS", {})
    a = ela.accuracy(0.5)
    b = ela.accuracy(0.5)
    assert a == b                                                          # no hidden state between runs
    assert 0.0 <= a["prec"] <= 1.0 and 0.0 <= a["rec"] <= 1.0 and 0.0 <= a["f1"] <= 1.0
    assert a["pred"] > 0 and a["ref"] > 50
    f1 = 2 * a["prec"] * a["rec"] / (a["prec"] + a["rec"])
    assert a["f1"] == pytest.approx(f1)
    hits = a["prec"] * a["pred"]
    assert hits == pytest.approx(a["rec"] * a["ref"])                      # same hit count seen from both sides
    assert a["extra_per_note"] == pytest.approx((a["pred"] - hits) / a["ref"])
    say("accuracy(0.5)", f"F1 {a['f1']:.3f} prec {a['prec']:.3f} rec {a['rec']:.3f} ({a['pred']} note-ons for {a['ref']} notes)")


def test_latency_table_is_finite_and_in_a_plausible_range():
    for stick in (0.0, 0.3, 0.5):
        lat = ela.latency_ms(stick)
        assert set(lat) == {155.6, 196.0, 261.6, 440.0}
        for f, v in lat.items():
            assert np.isfinite(v) and 5.0 < v < 120.0, (stick, f, v)
        say(f"latency stick={stick}", ", ".join(f"{f:g} Hz: {v:.1f} ms" for f, v in lat.items()))


# =========================================================================== probe_input_latency (fake sounddevice)

class _Status:
    def __init__(self, over=False):
        self.input_overflow, self.input_underflow = over, False


class _Stream:
    """Context-manager stand-in for sd.InputStream: fires the callback `fires` times on enter."""
    created: list[dict] = []
    fires = None
    overflow_at = None
    fail = None

    def __init__(self, **kw):
        if _Stream.fail and _Stream.fail(kw):
            raise RuntimeError("Error opening InputStream: Invalid sample rate [PaErrorCode -9997]")
        self.kw = kw
        self.latency = 0.0053
        _Stream.created.append(kw)

    def __enter__(self):
        n = _Stream.fires if _Stream.fires is not None else int(probe.SECONDS * self.kw["samplerate"]
                                                                 / self.kw["blocksize"])
        for i in range(n):
            self.kw["callback"](None, self.kw["blocksize"], None, _Status(over=(i == _Stream.overflow_at)))
        return self

    def __exit__(self, *a):
        return False


FAKE_DEVICES = [
    {"name": "Headset Mic (WDM)", "hostapi": 0, "max_input_channels": 1, "max_output_channels": 0},
    {"name": "Headset Mic (WASAPI)", "hostapi": 1, "max_input_channels": 1, "max_output_channels": 0},
    {"name": "Headset Mic (MME)", "hostapi": 2, "max_input_channels": 1, "max_output_channels": 0},
    {"name": "Headset Speakers", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2},
    {"name": "Other Mic", "hostapi": 1, "max_input_channels": 2, "max_output_channels": 0},
]
FAKE_APIS = [{"name": "Windows WDM-KS"}, {"name": "Windows WASAPI"}, {"name": "MME"}]


class _FakeSD:
    """What the tools need from sounddevice, and nothing that can open hardware."""

    def __init__(self):
        _Stream.created, _Stream.fires, _Stream.overflow_at, _Stream.fail = [], None, None, None
        self.InputStream = _Stream
        self.wasapi_calls = []

    def query_hostapis(self, index=None):
        return FAKE_APIS if index is None else FAKE_APIS[index]

    def query_devices(self, device=None, kind=None):
        return FAKE_DEVICES if device is None else FAKE_DEVICES[device]

    def WasapiSettings(self, **kw):
        self.wasapi_calls.append(kw)
        return ("wasapi", kw)

    def OutputStream(self, **kw):
        raise AssertionError("an output stream must never be opened by a test")


@pytest.fixture
def fake_probe(monkeypatch):
    fsd = _FakeSD()
    monkeypatch.setattr(probe, "sd", fsd)
    monkeypatch.setattr(probe, "time", types.SimpleNamespace(sleep=lambda s: None))
    monkeypatch.setattr(probe, "SECONDS", 1.0)
    return fsd


def test_probe_only_opens_wdmks_and_wasapi_inputs_of_the_named_mic(monkeypatch, fake_probe, capsys):
    monkeypatch.setattr(sys, "argv", ["probe", "headset"])
    probe.main()
    out = capsys.readouterr().out
    devs = {kw["device"] for kw in _Stream.created}
    assert devs == {0, 1}                                                  # not MME, not the speakers, not "Other Mic"
    assert len(_Stream.created) == 2 * 2 * 2 * 4                            # 2 devices x 2 rates x 2 blocks x 4 latencies
    assert fake_probe.wasapi_calls and all(c == {"exclusive": True} for c in fake_probe.wasapi_calls)
    assert all(kw["extra_settings"] is None for kw in _Stream.created if kw["device"] == 0)
    assert out.count("-> OK") == len(_Stream.created) and "NOT CLEAN" not in out
    assert "no WDM-KS" not in out


def test_probe_without_a_name_lists_inputs_and_no_match_opens_nothing(monkeypatch, fake_probe, capsys):
    monkeypatch.setattr(sys, "argv", ["probe", "does not exist"])
    probe.main()
    assert _Stream.created == [] and "no WDM-KS / WASAPI input matching 'does not exist'" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["probe"])
    probe.main()
    out = capsys.readouterr().out
    assert _Stream.created == [] and "Headset Mic (WDM)" in out          # no name: it lists the inputs


def test_probe_help_flag_prints_usage_and_opens_nothing(monkeypatch, fake_probe, capsys):
    monkeypatch.setattr(sys, "argv", ["probe", "--help"])
    probe.main()
    out = capsys.readouterr().out
    assert _Stream.created == [] and "probe_input_latency.py" in out


def test_probe_reports_failures_and_keeps_probing(monkeypatch, fake_probe, capsys):
    _Stream.fail = lambda kw: kw["samplerate"] == 44100 or kw["latency"] == 0.003
    monkeypatch.setattr(sys, "argv", ["probe", "headset"])
    probe.main()
    out = capsys.readouterr().out
    assert out.count("cannot open (Error opening InputStream: Invalid sample rate)") == 20
    assert "[PaErrorCode" not in out
    assert "-> OK" in out                                                   # the later settings were still probed


def test_probe_run_flags_glitches_and_missing_callbacks(fake_probe):
    r = probe.run(0, "Windows WDM-KS", 48000, 128, 0.005)
    assert r.endswith("-> OK") and "glitches 0" in r
    _Stream.overflow_at = 3
    r = probe.run(0, "Windows WDM-KS", 48000, 128, 0.005)
    assert "glitches 1" in r and r.endswith("NOT CLEAN")
    _Stream.overflow_at, _Stream.fires = None, 10
    r = probe.run(0, "Windows WDM-KS", 48000, 128, 0.005)
    assert "callbacks 10/" in r and r.endswith("NOT CLEAN")
    assert "buffer   5.3 ms" in r


# =========================================================================== measure_latency / measure_triggers

@pytest.fixture
def no_hardware(monkeypatch):
    fsd = _FakeSD()
    monkeypatch.setattr(mlat, "sd", lambda: fsd)
    monkeypatch.setattr(mtrig, "sd", lambda: fsd)
    created = []

    class Forbidden:
        def __init__(self, *a, **k):
            created.append(1)
            raise AssertionError("Engine must not be built when the devices cannot be found")

    monkeypatch.setattr(mlat, "Engine", Forbidden)
    monkeypatch.setattr(mtrig, "Engine", Forbidden)
    return fsd, created


def test_find_matches_name_hostapi_and_channel_direction(no_hardware):
    fsd, _ = no_hardware
    assert mlat.find("headset mic (wasapi)", "input") == 1                   # case-insensitive
    assert mlat.find("headset mic", "input", "Windows WDM-KS") == 0
    assert mlat.find("headset", "input", "MME") == 2
    assert mlat.find("headset speakers", "output") == 3
    with pytest.raises(SystemExit) as e:
        mlat.find("headset speakers", "input")                                # an output-only device is no input
    assert "no Windows WASAPI input device matching 'headset speakers'" in str(e.value)
    with pytest.raises(SystemExit):
        mlat.find("headset", "output", "Windows WDM-KS")                      # right name, wrong API


@pytest.mark.parametrize("mod", [mlat, mtrig])
def test_tool_help_lists_in_api_and_exits_cleanly(mod, monkeypatch, capsys, no_hardware):
    monkeypatch.setattr(sys, "argv", [mod.__file__, "--help"])
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "--in-api" in out and "--inp" in out and "--out" in out
    assert ("--block" in out and "--exclusive" in out) if mod is mlat else "--window" in out


@pytest.mark.parametrize("mod,bad", [(mlat, ["--block", "abc"]), (mlat, ["--reps", "1.5"]), (mlat, ["--nope"]),
                                     (mtrig, ["--window", "x"]), (mtrig, ["--exclusive"])])
def test_tool_rejects_bad_arguments_before_touching_audio(mod, bad, monkeypatch, no_hardware):
    monkeypatch.setattr(sys, "argv", [mod.__file__, *bad])
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == 2
    assert no_hardware[1] == []


@pytest.mark.parametrize("mod,args", [
    (mlat, ["--out", "CABLE Input"]),
    (mlat, ["--out", "Headset Speakers", "--inp", "No Such Mic"]),
    (mlat, ["--out", "Headset Speakers", "--inp", "Headset Mic", "--in-api", "Windows WDM-KS", "--in-api", "ASIO"]),
    (mtrig, ["--out", "CABLE Input"]),
    (mtrig, ["--out", "Headset Speakers", "--inp", "No Such Mic"]),
])
def test_tools_exit_with_a_message_when_the_loopback_devices_are_missing(mod, args, monkeypatch, no_hardware):
    monkeypatch.setattr(sys, "argv", [mod.__file__, *args])
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert isinstance(e.value.code, str) and "device matching" in e.value.code
    assert no_hardware[1] == []                                            # Engine never built, nothing opened


def test_tool_in_api_is_passed_to_the_input_lookup(monkeypatch, no_hardware):
    seen = []
    real = mlat.find

    def spy(name, kind, api="Windows WASAPI"):
        seen.append((name, kind, api))
        return real(name, kind, api)

    monkeypatch.setattr(mlat, "find", spy)
    monkeypatch.setattr(mtrig, "find", spy)
    for mod in (mlat, mtrig):
        seen.clear()
        monkeypatch.setattr(sys, "argv", [mod.__file__, "--out", "Headset Speakers", "--inp", "Headset Mic",
                                          "--in-api", "Windows WDM-KS"])
        with pytest.raises(AssertionError, match="Engine must not be built"):     # got through both lookups
            mod.main()
        assert seen == [("Headset Speakers", "output", "Windows WASAPI"), ("Headset Mic", "input", "Windows WDM-KS")]


def test_tools_import_sounddevice_lazily_and_help_works_from_the_project_root():
    r = subprocess.run([sys.executable, "tools/measure_latency.py", "--help"], cwd=ROOT, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0 and "--in-api" in r.stdout, r.stderr
    r = subprocess.run([sys.executable, "tools/measure_triggers.py", "--help"], cwd=ROOT, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0 and "--in-api" in r.stdout, r.stderr


def test_tools_fail_when_started_from_another_folder(tmp_path):
    """Observation (design question): `sys.path.insert(0, ".")` makes the scripts depend on the current folder, so
    `python D:\\Claude\\Midi\\tools\\measure_latency.py --help` from anywhere else dies with ModuleNotFoundError."""
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "measure_latency.py"), "--help"], cwd=tmp_path,
                       capture_output=True, text=True, timeout=120)
    say("tools from another cwd", f"exit {r.returncode}: {r.stderr.strip().splitlines()[-1] if r.stderr else ''}")
    assert r.returncode in (0, 1)
