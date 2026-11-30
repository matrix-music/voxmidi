# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-folder build of VoxMIDI -> dist/VoxMIDI/VoxMIDI.exe (windowed, no console).

Build with tools/build_exe.ps1 (it sets the D: work/dist/cache folders). Run by hand with
    python -m PyInstaller --noconfirm --workpath build --distpath dist packaging/voxmidi.spec
"""
from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).resolve().parent            # SPECPATH = the folder holding this spec

# The 808 drum kit: voxmidi/sounds/kit.py finds it through Path(__file__).parent / "kit", and a frozen
# module's __file__ sits at <bundle>/voxmidi/sounds/kit.pyc, so the WAVs go to voxmidi/sounds/kit.
KIT_WAVS = sorted((ROOT / "voxmidi" / "sounds" / "kit").glob("*.wav"))
datas = [(str(w), "voxmidi/sounds/kit") for w in KIT_WAVS]
datas += [(str(ROOT / "voxmidi" / "ui" / "assets" / n), "voxmidi/ui/assets") for n in ("voxmidi.ico", "voxmidi.png")]
datas += [(str(ROOT / "LICENSE"), ".")]
datas += collect_data_files("_sounddevice_data")   # the PortAudio DLLs (also the ASIO build the app enables)

binaries = collect_dynamic_libs("rtmidi")          # python-rtmidi's extension (+ its bundled DLLs, if any)

hiddenimports = [
    "rtmidi",
    "mido.backends.rtmidi",                        # mido loads its backend by name at runtime
    "_sounddevice_data",
]
hiddenimports += collect_submodules("voxmidi")     # lazily imported UI/engine modules

# Qt: the app uses QtCore/QtGui/QtWidgets only. Leaving the other bindings out also drops their Qt DLLs
# (QtQuick, QtPdf, QtMultimedia, ... are the bulk of PyQt6) and plugins.
UNUSED_QT = [
    "QAxContainer", "QtBluetooth", "QtDBus", "QtDesigner", "QtHelp", "QtMultimedia", "QtMultimediaWidgets",
    "QtNetwork", "QtNfc", "QtOpenGL", "QtOpenGLWidgets", "QtPdf", "QtPdfWidgets", "QtPositioning",
    "QtPrintSupport", "QtQml", "QtQuick", "QtQuick3D", "QtQuickWidgets", "QtRemoteObjects", "QtSensors",
    "QtSerialPort", "QtSpatialAudio", "QtSql", "QtStateMachine", "QtSvg", "QtSvgWidgets", "QtTest",
    "QtTextToSpeech", "QtWebChannel", "QtWebSockets", "QtXml", "QtWebEngineCore", "QtWebEngineWidgets",
    "QtWebEngineQuick", "QtDataVisualization", "QtCharts", "QtGraphs", "QtLocation", "QtNetworkAuth",
    "QtScxml", "QtHttpServer", "QtConcurrent", "uic", "lupdate",
]
excludes = [f"PyQt6.{m}" for m in UNUSED_QT]
excludes += [
    "tkinter", "_tkinter", "matplotlib", "pandas", "IPython", "jupyter", "notebook", "PIL", "sympy",
    "pytest", "_pytest", "pluggy", "iniconfig", "pygments", "setuptools", "pkg_resources", "distutils",
    "test", "tests",
    "PyQt5", "PySide2", "PySide6", "wx",
    "ssl", "_ssl",                       # nothing here talks to the network (drops OpenSSL, ~9 MB)
]

a = Analysis(
    [str(ROOT / "packaging" / "voxmidi_launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    # numba reads the source of @njit(cache=True) functions (file stamps for its cache index), so ship the
    # voxmidi sources next to the byte-code.
    module_collection_mode={"voxmidi": "pyz+py"},
)
# Qt files the widgets-only app never loads: the 20 MB software-OpenGL fallback (nothing here uses OpenGL),
# the PDF/SVG stacks and their image-format plugins, the rarely used image formats, and the Qt translations.
_DROP_BINARIES = ("opengl32sw.dll", "qt6pdf.dll", "qt6svg.dll", "qt6network.dll", "qpdf.dll", "qsvg.dll",
                  "qsvgicon.dll", "qicns.dll", "qtga.dll", "qtiff.dll", "qwbmp.dll", "qwebp.dll",
                  "qminimal.dll", "qtuiotouchplugin.dll")


def _keep_binary(entry):
    return Path(entry[0]).name.lower() not in _DROP_BINARIES


def _keep_data(entry):
    dest = entry[0].replace("\\", "/").lower()
    return not ("pyqt6/qt6/translations" in dest and dest.endswith(".qm"))


a.binaries = TOC([e for e in a.binaries if _keep_binary(e)])
a.datas = TOC([e for e in a.datas if _keep_data(e)])
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VoxMIDI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,                  # UPX breaks Qt/numba DLLs and slows start-up
    console=False,              # windowed: no console window (see voxmidi.app.prepare_frozen_runtime)
    icon=str(ROOT / "build" / "voxmidi.icns") if sys.platform == "darwin" else str(ROOT / "voxmidi" / "ui" / "assets" / "voxmidi.ico"),
    target_arch="arm64" if sys.platform == "darwin" else None,
    disable_windowed_traceback=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="VoxMIDI",
)


if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="VoxMIDI.app",
        icon=str(ROOT / "build" / "voxmidi.icns"),
        bundle_identifier="org.voxmidi.experimental",
        info_plist={
            "NSMicrophoneUsageDescription": "VoxMIDI uses your microphone to convert your voice into MIDI and play instruments.",
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "13.0",
        },
    )
