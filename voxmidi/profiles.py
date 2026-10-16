"""Profiles: everything personal about a setup (mic calibration, trained triggers,
key, chords, trackers, ...) saved as one JSON file, so a different mic or a
different user is one click away.

File layout (schema 1)::

    {"schema": 1, "app": "VoxMIDI", "name": "...", "notes": "...", "created": "ISO time",
     "performance": {...}, "trackers": {...}, "chords": {...}, "triggers": {...},
     "sounds": {...}}                      # "sounds" only if the engine has sound settings

Behaviour worth knowing
-----------------------
* ``apply_profile`` is all or nothing. The whole profile is validated first (structure,
  then every section is dry-run through the real loader on throwaway engines), and only
  then applied. If something still fails while applying, the engine is rolled back to
  the state it had before the call. Either way the caller gets a ``ProfileError`` that
  names the section.
* A MISSING section resets that part of the engine to its defaults, so switching from a
  busy profile to a sparse one never leaks settings from the previous profile. The same
  goes for fields missing inside a present section (they are filled from the defaults
  before loading; the engine loaders would otherwise keep the old value for some of them,
  e.g. one tracker or one vowel that the profile does not mention).
* Unknown top-level keys are ignored. A newer ``schema`` raises ``ProfileError``
  ("made by a newer VoxMIDI") instead of being half understood.
* The trigger bank carries its own analysis window (``window_ms``), and so does
  ``performance``. When a profile has no ``triggers`` section the (empty) default bank
  takes the window the performance section just set, so the two never disagree.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import unicodedata
from datetime import datetime
from pathlib import Path

SCHEMA_VERSION = 1
APP_NAME = "VoxMIDI"
MAX_NAME_LENGTH = 100

# (section name, engine getter name, engine loader name). Order matters when applying:
# the key (performance) has to be in place before the chord table is computed.
_CORE_SECTIONS = ("performance", "trackers", "chords", "triggers")
_MERGED_SECTIONS = ("performance", "trackers", "chords")  # filled in from defaults first
_SECTION_ORDER = ("performance", "trackers", "chords", "triggers", "sounds")


class ProfileError(ValueError):
    """A profile (or a profile file / name) cannot be used. The message is meant to be shown."""


# --------------------------------------------------------------------------- engine access

def _new_engine(samplerate: int | None = None):
    from .audio.engine import Engine, EngineConfig
    cfg = EngineConfig()
    if samplerate:
        try:
            cfg.samplerate = int(samplerate)
        except Exception:
            pass
    return Engine(cfg)


def _has_sounds(engine) -> bool:
    return callable(getattr(engine, "sound_settings", None)) and callable(getattr(engine, "load_sound_settings", None))


def _get_section(engine, name: str):
    if name == "performance":
        return engine.performance_settings()
    if name == "trackers":
        return engine.tracker_settings()
    if name == "chords":
        return engine.chord_settings()
    if name == "triggers":
        return engine.trigger_bank.to_dict()
    if name == "sounds":
        return engine.sound_settings() if _has_sounds(engine) else None
    raise KeyError(name)


def _load_section(engine, name: str, data: dict) -> None:
    if name == "performance":
        engine.load_performance_settings(data)
    elif name == "trackers":
        engine.load_tracker_settings(data)
    elif name == "chords":
        engine.load_chord_settings(data)
    elif name == "triggers":
        engine.trigger_bank.load_dict(data)
        engine._refresh_triggers()
    elif name == "sounds":
        if _has_sounds(engine):
            engine.load_sound_settings(data)
    else:
        raise KeyError(name)


def _jsonable(obj):
    """Round-trip through JSON so a profile only ever holds plain JSON data."""
    try:
        return json.loads(json.dumps(obj, allow_nan=False))
    except (TypeError, ValueError) as e:
        raise ProfileError(f"settings cannot be stored as JSON: {e}") from e


def _merge(base, over):
    """Deep merge: dicts merge key by key, everything else in `over` replaces `base`."""
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for k, v in over.items():
            out[k] = _merge(base[k], v) if k in base else v
        return out
    return over


def _describe(e: Exception) -> str:
    if isinstance(e, KeyError):
        return f"missing field {e}"
    text = str(e) or type(e).__name__
    return text if isinstance(e, ValueError) else f"{type(e).__name__}: {text}"


# --------------------------------------------------------------------------- build

def build_profile(engine, name: str, notes: str = "") -> dict:
    """Snapshot the engine's personal settings as a JSON-ready profile dict."""
    name = _clean_name(name)
    profile = {"schema": SCHEMA_VERSION, "app": APP_NAME, "name": name, "notes": str(notes or ""),
               "created": datetime.now().astimezone().isoformat(timespec="seconds")}
    for sec in _CORE_SECTIONS:
        profile[sec] = _jsonable(_get_section(engine, sec))
    if _has_sounds(engine):
        sounds = engine.sound_settings()
        if sounds is not None:
            profile["sounds"] = _jsonable(sounds)
    return profile


# --------------------------------------------------------------------------- validate / apply

def _check_structure(profile) -> None:
    if not isinstance(profile, dict):
        raise ProfileError("a profile must be a JSON object")
    schema = profile.get("schema")
    if isinstance(schema, bool) or not isinstance(schema, int):
        raise ProfileError("not a VoxMIDI profile (missing or invalid 'schema')")
    if schema > SCHEMA_VERSION:
        raise ProfileError(f"this profile was made by a newer VoxMIDI (schema {schema}, "
                           f"this version understands up to {SCHEMA_VERSION})")
    if schema < 1:
        raise ProfileError(f"unknown profile schema {schema}")
    app = profile.get("app", APP_NAME)
    if app != APP_NAME:
        raise ProfileError(f"this profile was made by {app!r}, not {APP_NAME}")
    for key in ("name", "notes", "created"):
        if key in profile and not isinstance(profile[key], str):
            raise ProfileError(f"'{key}' must be text")
    for sec in _SECTION_ORDER:
        if sec in profile and not isinstance(profile[sec], dict):
            raise ProfileError(f"section '{sec}' must be an object, not {type(profile[sec]).__name__}")


def _prepared_sections(profile: dict, defaults) -> dict[str, dict]:
    """The data that will actually be loaded for each section: the profile's own data
    filled in from the defaults, or the defaults alone when the section is missing."""
    out: dict[str, dict] = {}
    for sec in _SECTION_ORDER:
        if sec == "sounds" and not _has_sounds(defaults):
            continue
        base = _get_section(defaults, sec)
        if base is None:
            continue
        if sec in profile:
            out[sec] = _merge(base, profile[sec]) if sec in _MERGED_SECTIONS else profile[sec]
        else:
            out[sec] = base
    return out


def validate_profile(profile: dict) -> None:
    """Raise ProfileError unless `profile` can be applied. Touches no real engine."""
    _check_structure(profile)
    sr = None
    tr = profile.get("triggers")
    if isinstance(tr, dict):
        try:
            sr = int(tr.get("sample_rate")) if tr.get("sample_rate") else None
        except (TypeError, ValueError):
            sr = None
    _validate_sections(profile, _new_engine(), _new_engine(sr))


def _strict_chord_overrides(chords: dict) -> None:
    """ChordMap.from_dict silently skips override entries it cannot parse (fine for a
    best-effort load, wrong for a profile: a typo would quietly lose a chord)."""
    from .chords.theory import parse_chord
    md = chords.get("map") or {}
    if not isinstance(md, dict):
        return  # the engine loader reports this one
    ov = md.get("overrides") or {}
    if not isinstance(ov, dict):
        raise ValueError("chord 'overrides' must be an object")
    for k, v in ov.items():
        try:
            int(k)
        except (TypeError, ValueError):
            raise ValueError(f"chord override key {k!r} is not a pitch class") from None
        if v is not None:
            if not isinstance(v, str):
                raise ValueError(f"chord override for {k} must be a chord name or null")
            parse_chord(v)  # ValueError names the bad chord


def _validate_sections(profile: dict, defaults, scratch) -> dict[str, dict]:
    sections = _prepared_sections(profile, defaults)
    for sec in _SECTION_ORDER:
        if sec not in sections:
            continue
        try:
            if sec == "chords":
                _strict_chord_overrides(sections[sec])
            _load_section(scratch, sec, copy.deepcopy(sections[sec]))
        except ProfileError:
            raise
        except Exception as e:
            raise ProfileError(f"section '{sec}' is invalid: {_describe(e)}") from e
    return sections


def apply_profile(engine, profile: dict) -> None:
    """Replace the engine's personal settings with the profile's (see module docstring).
    Raises ProfileError, leaving the engine untouched, if anything in it is invalid."""
    _check_structure(profile)
    sr = engine.config.samplerate
    defaults = _new_engine()
    scratch = _new_engine(sr)
    sections = _validate_sections(profile, defaults, scratch)  # raises before the engine is touched

    before = {sec: copy.deepcopy(_get_section(engine, sec)) for sec in _SECTION_ORDER
              if sec != "sounds" or _has_sounds(engine)}
    applied: list[str] = []
    current = "?"
    try:
        for current in _SECTION_ORDER:
            if current in sections:
                data = sections[current]
                if current == "triggers" and "triggers" not in profile:
                    # no trained triggers in the profile: the empty bank keeps the analysis
                    # window the performance section just set
                    data = dict(data, window_ms=engine.trigger_bank.window_ms)
                _load_section(engine, current, data)
                applied.append(current)
    except Exception as e:  # validated already, so this is rare: undo what was done
        for done in applied:
            try:
                if before.get(done) is not None:
                    _load_section(engine, done, before[done])
            except Exception:
                pass
        raise ProfileError(f"section '{current}' could not be applied: {_describe(e)} (rolled back)") from e


# --------------------------------------------------------------------------- store

def default_folder() -> Path:
    """%LOCALAPPDATA%\\VoxMIDI\\profiles (created on first use)."""
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / ".local" / "share"
    folder = root / "VoxMIDI" / "profiles"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_DEV_DIGITS = "0123456789\u00b9\u00b2\u00b3"  # Windows also reserves COM¹..LPT³ (superscripts)
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{d}" for d in _DEV_DIGITS), *(f"lpt{d}" for d in _DEV_DIGITS)}
_NAME_RE = re.compile(r'"name"\s*:\s*("(?:[^"\\]|\\.)*")')
_UNSET = object()
_STATE_FILE = "profiles.state"  # not *.json, so it never shows up as a profile


def _clean_name(name) -> str:
    if not isinstance(name, str):
        raise ProfileError("a profile name must be text")
    name = unicodedata.normalize("NFC", name).strip()
    name = re.sub(r"\s+", " ", name)
    if not name:
        raise ProfileError("a profile needs a name")
    if len(name) > MAX_NAME_LENGTH:
        raise ProfileError(f"profile names are limited to {MAX_NAME_LENGTH} characters")
    return name


def _filename(name: str) -> str:
    """A Windows-safe, case-insensitive file name for a display name. Names that had to be
    altered get a short hash so that 'a:b' and 'a_b' can never share a file."""
    base = _ILLEGAL.sub("_", name).rstrip(" .")
    if base.split(".")[0].lower() in _RESERVED:
        base = "_" + base
    changed = base != name
    if not base.strip("_ ."):
        base, changed = "profile", True
    stem = base.lower()
    if changed:
        stem += "-" + hashlib.sha1(name.casefold().encode("utf-8")).hexdigest()[:6]
    return stem + ".json"


class ProfileStore:
    """A folder of profile files. Display names are kept inside the JSON; file names are
    sanitized derivatives of them."""

    def __init__(self, folder: str | os.PathLike | None = None):
        self.folder = Path(folder) if folder is not None else default_folder()

    # -- paths / names

    def _path(self, name: str) -> Path:
        return self.folder / _filename(_clean_name(name))

    def _read_name(self, path: Path) -> str | None:
        """The display name of a profile file, reading only its head when possible."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                head = f.read(4096)
                m = _NAME_RE.search(head)
                if m:
                    return str(json.loads(m.group(1)))
                data = json.loads(head + f.read())
            if not isinstance(data, dict):
                return None
            n = data.get("name")
            return n if isinstance(n, str) and n.strip() else path.stem
        except (OSError, ValueError, RecursionError):
            return None

    def list(self) -> list[str]:
        """Display names, sorted case-insensitively. Unreadable files are skipped."""
        if not self.folder.is_dir():
            return []
        names = [n for n in (self._read_name(p) for p in self.folder.glob("*.json")) if n]
        return sorted(names, key=lambda s: (s.casefold(), s))

    def exists(self, name: str) -> bool:
        try:
            return self._path(name).is_file()
        except ProfileError:
            return False

    # -- file io

    def _write_json(self, path: Path, data: dict) -> None:
        try:
            text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as e:
            raise ProfileError(f"profile cannot be stored as JSON: {e}") from e
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.stem[:20] + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            for attempt in range(5):  # Windows: an indexer / antivirus can hold the target briefly
                try:
                    os.replace(tmp, path)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _read_json(self, path: Path) -> dict:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError as e:
            raise ProfileError(f"profile file not found: {path.name}") from e
        except (OSError, ValueError, RecursionError) as e:  # incl. UnicodeDecodeError, JSONDecodeError, deep nesting
            raise ProfileError(f"{path.name} is not a readable profile: {e}") from e
        if not isinstance(data, dict):
            raise ProfileError(f"{path.name} is not a VoxMIDI profile")
        return data

    # -- operations

    def save(self, name: str, profile: dict) -> str:
        """Write (or overwrite) a profile. Returns the display name used."""
        name = _clean_name(name)
        _check_structure(profile)
        data = dict(profile)
        data["name"] = name
        # keep "name" near the top of the file so list() only has to read the head
        ordered = {k: data[k] for k in ("schema", "app", "name") if k in data}
        ordered.update({k: v for k, v in data.items() if k not in ordered})
        self._write_json(self._path(name), ordered)
        return name

    def load(self, name: str) -> dict:
        path = self._path(name)
        data = self._read_json(path)
        _check_structure(data)
        return data

    def delete(self, name: str) -> None:
        path = self._path(name)
        try:
            path.unlink()
        except FileNotFoundError as e:
            raise ProfileError(f"no profile called {name!r}") from e
        if self._state().get("last_used") and self._same(self._state()["last_used"], name):
            self._write_state({})

    def rename(self, old: str, new: str) -> str:
        new = _clean_name(new)
        src, dst = self._path(old), self._path(new)
        if not src.is_file():
            raise ProfileError(f"no profile called {old!r}")
        if dst.exists() and dst != src and dst.resolve() != src.resolve():
            raise ProfileError(f"a profile called {new!r} already exists")
        data = self.load(old)
        was_last = self._same(self._state().get("last_used"), old)
        self.save(new, data)
        if src != dst:
            try:
                src.unlink()
            except FileNotFoundError:
                pass
        if was_last:
            self._write_state({"last_used": new})
        return new

    def export(self, name: str, path: str | os.PathLike) -> Path:
        """Copy a profile to `path` (a file, or an existing folder)."""
        data = self.load(name)
        dest = Path(path)
        if dest.is_dir():
            dest = dest / _filename(_clean_name(name))
        self._write_json(dest, data)
        return dest

    def import_(self, path: str | os.PathLike) -> str:
        """Add a profile file from anywhere. Validated first; a name clash gets ' (2)', ' (3)'..."""
        path = Path(path)
        data = self._read_json(path)
        validate_profile(data)
        raw = data.get("name")
        base = _clean_name(raw if isinstance(raw, str) and raw.strip() else path.stem)
        name, n = base, 2
        while self.exists(name):
            suffix = f" ({n})"
            name = base[: MAX_NAME_LENGTH - len(suffix)].rstrip() + suffix
            n += 1
        return self.save(name, data)

    # -- last used

    @staticmethod
    def _same(a, b) -> bool:
        if not isinstance(a, str) or not isinstance(b, str):
            return False
        try:
            return _filename(_clean_name(a)) == _filename(_clean_name(b))
        except ProfileError:
            return False

    def _state(self) -> dict:
        try:
            with open(self.folder / _STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write_state(self, data: dict) -> None:
        try:
            self._write_json(self.folder / _STATE_FILE, data)
        except OSError:
            pass  # remembering the last profile is a convenience, never a failure

    def last_used(self, name=_UNSET) -> str | None:
        """``last_used()`` -> the profile used last, if it still exists, else None.
        ``last_used("Name")`` remembers it; ``last_used(None)`` forgets it."""
        if name is _UNSET:
            last = self._state().get("last_used")
            return last if isinstance(last, str) and self.exists(last) else None
        if name is None:
            self._write_state({})
            return None
        name = _clean_name(name)
        self._write_state({"last_used": name})
        return name
