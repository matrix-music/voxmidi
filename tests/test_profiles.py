"""Profiles: round trip, all-or-nothing apply, missing sections, store."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from voxmidi import profiles
from voxmidi.audio.analyzer import KeySettings
from voxmidi.audio.engine import Engine
from voxmidi.profiles import ProfileError, ProfileStore, apply_profile, build_profile


# --------------------------------------------------------------------------- helpers

def snapshot(engine: Engine) -> str:
    """Every profile-relevant setting of an engine as one canonical string."""
    d = {"performance": engine.performance_settings(), "trackers": engine.tracker_settings(),
         "chords": engine.chord_settings(), "triggers": engine.trigger_bank.to_dict()}
    return json.dumps(d, sort_keys=True)


def train(engine: Engine, tid: int, takes: int = 12, seed: int = 0) -> None:
    rng = np.random.default_rng(seed + tid)
    engine.trigger_bank.start_training(tid)
    for _ in range(takes):
        engine.trigger_bank.add_take((rng.standard_normal(1232) * 0.1).astype(np.float32), -20.0)


def busy_engine(triggers: int = 2, takes: int = 12) -> Engine:
    e = Engine()
    e.set_key(KeySettings(2, "Dorian", None, frozenset({1, 6}), frozenset({50, 62})))
    e.set_auto_key(False)
    e.set_octave(-1)
    e.set_stickiness(0.8)
    e.set_bend(True, "trubend", 5)
    e.set_melody_channel(3)
    e.set_trigger_channel(10)
    e.set_gate_db(-42.0)
    e.set_input_gain_db(4.5)
    e.set_pitch_range(80.0, 1800.0)
    e.set_trigger_window_ms(10.0)
    e.set_tracker("aaa", cc=21, channel=2, out_max=100, invert=True)
    e.set_tracker("env", cc=30, smoothing_ms=120.0)
    e.vowel_model.calibrate("aaa", [(700.0 + i, 1100.0 + i) for i in range(20)])
    e.set_chord_preset("Sevenths")
    e.set_chord_override(2, "C/E")
    e.set_chord_override(4, "Am7")
    e.set_chord_voicing(shift=1, inversion=2, spread="open", bass=True)
    e.set_chord_channel(5)
    e.set_chord_bend(True)
    e.set_chords_enabled(True)
    for i in range(triggers):
        tid = e.trigger_bank.add(f"Hit {i}", 36 + 2 * i)
        train(e, tid, takes)
    e._refresh_triggers()
    return e


@pytest.fixture(scope="module")
def busy():
    return busy_engine()


@pytest.fixture
def store(tmp_path):
    return ProfileStore(tmp_path / "profiles")


# --------------------------------------------------------------------------- round trip

def test_round_trip_through_a_saved_file(busy, store):
    prof = build_profile(busy, "Studio mic", "SM58, 10 cm")
    assert prof["schema"] == profiles.SCHEMA_VERSION == 1
    assert prof["app"] == "VoxMIDI" and prof["name"] == "Studio mic" and prof["notes"] == "SM58, 10 cm"
    assert prof["created"]
    store.save("Studio mic", prof)
    loaded = store.load("Studio mic")

    fresh = Engine()
    assert snapshot(fresh) != snapshot(busy)
    apply_profile(fresh, loaded)

    assert fresh.performance_settings() == busy.performance_settings()
    assert fresh.tracker_settings() == busy.tracker_settings()
    assert fresh.chord_settings() == busy.chord_settings()
    assert fresh.trigger_bank.to_dict() == busy.trigger_bank.to_dict()
    assert snapshot(fresh) == snapshot(busy)
    # and the interesting values really are the configured ones
    ps = fresh.performance_settings()
    assert ps["key"]["scale"] == "Dorian" and ps["key"]["muted_notes"] == [50, 62]
    assert ps["octave"] == -1 and ps["stickiness"] == 0.8 and ps["bend"]["mode"] == "trubend"
    assert fresh.vowel_model.to_dict()["aaa"][3] is True  # calibrated flag survived
    assert [t.name for t in fresh.trigger_bank.triggers] == ["Hit 0", "Hit 1"]
    assert all(len(t.clips) == 12 for t in fresh.trigger_bank.triggers)


def test_profile_is_plain_json(busy):
    prof = build_profile(busy, "x")
    assert json.loads(json.dumps(prof, allow_nan=False)) == prof


def test_applying_twice_is_stable(busy):
    prof = build_profile(busy, "x")
    e = Engine()
    apply_profile(e, prof)
    once = snapshot(e)
    apply_profile(e, prof)
    assert snapshot(e) == once


def test_sound_settings_are_included_when_the_engine_has_them(monkeypatch):
    class WithSounds(Engine):
        _sounds = {"enabled": True, "preset": "Bass"}

        def sound_settings(self):
            return dict(self._sounds)

        def load_sound_settings(self, d):
            if d.get("preset") not in ("Lead", "Bass", "Pad"):
                raise ValueError("bad preset")
            self._sounds = dict(d)

    e = WithSounds()
    prof = build_profile(e, "s")
    assert prof["sounds"] == {"enabled": True, "preset": "Bass"}
    other = WithSounds()
    other._sounds = {"enabled": False, "preset": "Lead"}
    apply_profile(other, prof)
    assert other._sounds == {"enabled": True, "preset": "Bass"}
    bad = copy.deepcopy(prof)
    bad["sounds"]["preset"] = "Kazoo"
    before = snapshot(other)
    with pytest.raises(ProfileError, match="sounds"):
        apply_profile(other, bad)
    assert snapshot(other) == before and other._sounds == {"enabled": True, "preset": "Bass"}


def test_engine_without_sound_settings_skips_them(busy):
    assert "sounds" not in build_profile(Engine(), "plain") or hasattr(Engine, "sound_settings")
    prof = build_profile(busy, "x")
    prof["sounds"] = {"anything": 1}
    e = Engine()
    if not hasattr(e, "load_sound_settings"):
        apply_profile(e, prof)  # silently ignored


# --------------------------------------------------------------------------- all or nothing

def _corruptions(prof: dict):
    """(label, section expected in the message, corrupted copy)"""
    def mod(fn):
        p = copy.deepcopy(prof)
        fn(p)
        return p

    yield "perf not a dict", "performance", mod(lambda p: p.__setitem__("performance", [1, 2]))
    yield "perf gate string", "performance", mod(lambda p: p["performance"].__setitem__("gate_db", "loud"))
    yield "perf bad scale", "performance", mod(lambda p: p["performance"]["key"].__setitem__("scale", "Nonsense"))
    yield "perf bad bend mode", "performance", mod(lambda p: p["performance"]["bend"].__setitem__("mode", "warp"))
    yield "perf bad bool", "performance", mod(lambda p: p["performance"].__setitem__("pitch_enabled", "yes"))
    yield "perf muted not iterable", "performance", mod(lambda p: p["performance"]["key"].__setitem__("muted_notes", 5))
    yield "perf bad pitch range", "performance", mod(lambda p: p["performance"].__setitem__("fmax", 10.0))
    yield "trackers bad cc", "trackers", mod(lambda p: p["trackers"]["trackers"]["aaa"].__setitem__("cc", 9999))
    yield "trackers not dict", "trackers", mod(lambda p: p["trackers"].__setitem__("trackers", ["aaa"]))
    yield "trackers entry wrong type", "trackers", mod(lambda p: p["trackers"]["trackers"].__setitem__("env", 3))
    yield "vowels garbage", "trackers", mod(lambda p: p["trackers"].__setitem__("vowels", {"aaa": "nope"}))
    yield "chords bad name", "chords", mod(lambda p: p["chords"]["map"]["overrides"].__setitem__("0", "Hmaj13#9"))
    yield "chords bad preset", "chords", mod(lambda p: p["chords"]["map"].__setitem__("preset", "Jazz"))
    yield "chords bad spread", "chords", mod(lambda p: p["chords"]["voicing"].__setitem__("spread", "huge"))
    yield "chords not dict", "chords", mod(lambda p: p.__setitem__("chords", "Am"))
    yield "triggers bad base64", "triggers", mod(lambda p: p["triggers"]["triggers"][1]["clips"].__setitem__(3, "!!not base64!!"))
    yield "triggers bad schema", "triggers", mod(lambda p: p["triggers"].__setitem__("schema", 99))
    yield "triggers missing id", "triggers", mod(lambda p: p["triggers"]["triggers"][0].pop("id"))
    yield "triggers not list", "triggers", mod(lambda p: p["triggers"].__setitem__("triggers", 7))
    yield "wrong schema type", "schema", mod(lambda p: p.__setitem__("schema", "one"))
    yield "no schema", "schema", mod(lambda p: p.pop("schema"))
    yield "schema zero", "schema", mod(lambda p: p.__setitem__("schema", 0))
    yield "foreign app", "VoxMIDI", mod(lambda p: p.__setitem__("app", "Other"))


def test_every_corruption_raises_profile_error_and_leaves_the_engine_untouched(busy):
    good = build_profile(busy, "good")
    target = busy_engine(triggers=1, takes=4)
    target.set_octave(1)
    before = snapshot(target)
    cases = list(_corruptions(good))
    assert len(cases) >= 20
    for label, expect, bad in cases:
        with pytest.raises(ProfileError, match=expect):
            apply_profile(target, bad)
        assert snapshot(target) == before, f"engine changed by: {label}"
    # and the good profile still applies afterwards
    apply_profile(target, good)
    assert snapshot(target) == snapshot(busy)


def test_not_a_dict_at_all(busy):
    e = Engine()
    for junk in (None, [], "profile", 3):
        with pytest.raises(ProfileError):
            apply_profile(e, junk)


def test_profile_error_is_a_value_error():
    assert issubclass(ProfileError, ValueError)


def test_failure_while_applying_rolls_back(busy, monkeypatch):
    """Validation passes but the real engine fails halfway: the engine is restored."""
    good = build_profile(busy, "good")
    target = Engine()
    before = snapshot(target)

    def boom(self, d):
        raise RuntimeError("disk on fire")

    real = type(target).load_chord_settings
    calls = {"n": 0}

    def flaky(self, d):  # fine for the scratch engines, fails on the real one
        if self is target:
            boom(self, d)
        return real(self, d)

    monkeypatch.setattr(type(target), "load_chord_settings", flaky)
    with pytest.raises(ProfileError, match="chords.*rolled back"):
        apply_profile(target, good)
    monkeypatch.undo()
    assert snapshot(target) == before


# --------------------------------------------------------------------------- missing sections

def test_missing_sections_reset_to_defaults(busy):
    sparse = {"schema": 1, "app": "VoxMIDI", "name": "Nearly empty"}
    e = busy_engine()
    assert snapshot(e) != snapshot(Engine())
    apply_profile(e, sparse)
    assert snapshot(e) == snapshot(Engine())
    assert e.vowel_model.to_dict() == Engine().vowel_model.to_dict()
    assert e.trigger_bank.triggers == []


def test_fields_missing_inside_a_section_reset_too(busy):
    """Only one tracker / one vowel / one chord override mentioned: the rest is default."""
    e = busy_engine()
    sparse = {"schema": 1,
              "performance": {"octave": 2},
              "trackers": {"trackers": {"eee": {"cc": 44}}},
              "chords": {"enabled": True}}
    apply_profile(e, sparse)
    d = Engine()
    d.set_octave(2)
    d.set_tracker("eee", cc=44)
    d.set_chords_enabled(True)
    assert snapshot(e) == snapshot(d)
    assert e.tracker_settings()["trackers"]["aaa"] == Engine().tracker_settings()["trackers"]["aaa"]
    assert e.vowel_model.to_dict()["aaa"][3] is False  # calibration gone


def test_missing_triggers_section_keeps_the_performance_window():
    e = busy_engine(triggers=1, takes=3)
    apply_profile(e, {"schema": 1, "performance": {"trigger_window_ms": 12.0}})
    assert e.trigger_bank.triggers == []
    assert e.trigger_bank.window_ms == 12.0
    assert e.performance_settings()["trigger_window_ms"] == 12.0


def test_switching_between_two_real_profiles(busy):
    a = build_profile(busy, "A")
    other = Engine()
    other.set_key(KeySettings(7, "Major"))
    other.set_octave(1)
    b = build_profile(other, "B")
    e = Engine()
    apply_profile(e, a)
    apply_profile(e, b)
    assert snapshot(e) == snapshot(other)
    apply_profile(e, a)
    assert snapshot(e) == snapshot(busy)


# --------------------------------------------------------------------------- versions

def test_newer_schema_is_refused(busy):
    prof = build_profile(busy, "future")
    prof["schema"] = profiles.SCHEMA_VERSION + 1
    e = busy_engine(triggers=1, takes=2)
    before = snapshot(e)
    with pytest.raises(ProfileError, match="newer VoxMIDI"):
        apply_profile(e, prof)
    assert snapshot(e) == before


def test_unknown_keys_are_ignored(busy):
    prof = build_profile(busy, "x")
    prof["from_the_future"] = {"a": [1, 2, 3]}
    prof["sounds_v9"] = 5
    e = Engine()
    apply_profile(e, prof)
    assert snapshot(e) == snapshot(busy)


# --------------------------------------------------------------------------- store

NASTY = ["Studio mic", "Ünï côdé ✓", "สมชาย - ไมค์", "a<b>c:d\"e/f\\g|h?i*j", "CON", "trailing dot.", "  spaced   out  ",
         "....", "x" * 100]


def test_names_with_spaces_unicode_and_illegal_characters_round_trip(store, busy):
    for n in NASTY:
        prof = build_profile(busy, "ignored")
        shown = store.save(n, prof)
        assert store.exists(n)
        assert store.load(n)["name"] == shown
    listed = store.list()
    assert len(listed) == len(NASTY)
    for n in NASTY:
        shown = " ".join(n.split())
        assert shown in listed
    assert listed == sorted(listed, key=lambda s: (s.casefold(), s))
    # every file on disk is a legal Windows name
    for p in store.folder.iterdir():
        assert not set('<>:"/\\|?*').intersection(p.name), p.name


def test_names_that_sanitize_alike_do_not_collide(store, busy):
    prof = build_profile(busy, "x")
    store.save("a:b", prof)
    store.save("a_b", prof)
    store.save("a|b", prof)
    assert store.list() == ["a_b", "a:b", "a|b"] or sorted(store.list()) == sorted(["a:b", "a_b", "a|b"])
    assert len(store.list()) == 3


def test_case_differences_are_the_same_profile(store, busy):
    prof = build_profile(busy, "x")
    store.save("Vocal", prof)
    store.save("vocal", prof)
    assert store.list() == ["vocal"]
    assert store.exists("VOCAL")


def test_empty_names_are_refused(store, busy):
    prof = build_profile(busy, "x")
    for bad in ("", "   ", "\t\n"):
        with pytest.raises(ProfileError):
            store.save(bad, prof)
        with pytest.raises(ProfileError):
            build_profile(busy, bad)
    assert store.list() == []


def test_save_is_atomic_and_overwrites(store, busy):
    prof = build_profile(busy, "x")
    store.save("p", prof)
    first = store.load("p")["created"]
    prof2 = copy.deepcopy(prof)
    prof2["notes"] = "second"
    store.save("p", prof2)
    assert store.load("p")["notes"] == "second"
    assert store.list() == ["p"]
    assert not [p for p in store.folder.iterdir() if p.suffix == ".tmp"]
    assert first  # created stamp preserved from whatever the caller passed


def test_failed_save_leaves_old_file_and_no_tmp(store, busy):
    prof = build_profile(busy, "x")
    store.save("p", prof)
    bad = dict(prof, notes=float("nan"))
    bad["notes"] = prof["notes"]
    bad["performance"] = dict(prof["performance"], gate_db=float("nan"))
    with pytest.raises(ProfileError):
        store.save("p", bad)
    assert store.load("p")["performance"]["gate_db"] == prof["performance"]["gate_db"]
    assert not [p for p in store.folder.iterdir() if p.suffix == ".tmp"]


def test_delete(store, busy):
    store.save("a", build_profile(busy, "a"))
    store.save("b", build_profile(busy, "b"))
    store.delete("a")
    assert store.list() == ["b"] and not store.exists("a")
    with pytest.raises(ProfileError):
        store.delete("a")
    with pytest.raises(ProfileError):
        store.load("a")


def test_rename(store, busy):
    prof = build_profile(busy, "old")
    store.save("old", prof)
    store.save("taken", prof)
    assert store.rename("old", "New: name") == "New: name"
    assert store.list() == ["New: name", "taken"]
    assert store.load("New: name")["name"] == "New: name"
    with pytest.raises(ProfileError, match="already exists"):
        store.rename("New: name", "taken")
    with pytest.raises(ProfileError, match="no profile"):
        store.rename("ghost", "z")
    with pytest.raises(ProfileError):
        store.rename("taken", " ")
    assert store.rename("taken", "TAKEN") == "TAKEN"  # case-only rename is allowed
    assert store.list() == ["New: name", "TAKEN"]


def test_load_bad_json_raises_profile_error(store):
    store.folder.mkdir(parents=True)
    (store.folder / "broken.json").write_text("{not json", encoding="utf-8")
    (store.folder / "list.json").write_text("[1,2]", encoding="utf-8")
    assert store.list() == []  # unreadable files are skipped, not fatal
    with pytest.raises(ProfileError):
        store.load("broken")
    with pytest.raises(ProfileError):
        store.load("list")
    with pytest.raises(ProfileError):
        store.load("missing")


def test_export_and_import_with_name_clash(store, busy, tmp_path):
    prof = build_profile(busy, "Mic A")
    store.save("Mic A", prof)
    out = tmp_path / "elsewhere" / "mic_a.json"
    out.parent.mkdir()
    store.export("Mic A", out)
    assert json.loads(out.read_text(encoding="utf-8"))["name"] == "Mic A"
    # export into an existing folder uses a file name
    assert store.export("Mic A", out.parent).parent == out.parent

    other = ProfileStore(tmp_path / "other")
    assert other.import_(out) == "Mic A"
    assert other.import_(out) == "Mic A (2)"
    assert other.import_(out) == "Mic A (3)"
    assert other.list() == ["Mic A", "Mic A (2)", "Mic A (3)"]
    assert other.load("Mic A (2)")["name"] == "Mic A (2)"
    e = Engine()
    apply_profile(e, other.load("Mic A (3)"))
    assert snapshot(e) == snapshot(busy)


def test_import_validates_and_nothing_is_added_on_failure(store, busy, tmp_path):
    prof = build_profile(busy, "bad one")
    prof["chords"]["map"]["preset"] = "Jazz"
    f = tmp_path / "bad.json"
    f.write_text(json.dumps(prof), encoding="utf-8")
    with pytest.raises(ProfileError, match="chords"):
        store.import_(f)
    g = tmp_path / "garbage.json"
    g.write_text("hello", encoding="utf-8")
    with pytest.raises(ProfileError):
        store.import_(g)
    newer = build_profile(busy, "n")
    newer["schema"] = 2
    h = tmp_path / "new.json"
    h.write_text(json.dumps(newer), encoding="utf-8")
    with pytest.raises(ProfileError, match="newer"):
        store.import_(h)
    with pytest.raises(ProfileError):
        store.import_(tmp_path / "nothing_here.json")
    assert store.list() == []


def test_import_without_a_name_uses_the_file_name(store, tmp_path):
    f = tmp_path / "My Voice.json"
    f.write_text(json.dumps({"schema": 1}), encoding="utf-8")
    assert store.import_(f) == "My Voice"


def test_last_used(store, busy):
    assert store.last_used() is None
    store.save("one", build_profile(busy, "one"))
    store.save("two", build_profile(busy, "two"))
    assert store.last_used("two") == "two"
    assert store.last_used() == "two"
    assert store.list() == ["one", "two"]  # the state file is not a profile
    # renaming follows, deleting forgets, a vanished file is not offered
    store.rename("two", "three")
    assert store.last_used() == "three"
    store.delete("three")
    assert store.last_used() is None
    store.last_used("one")
    store.last_used(None)
    assert store.last_used() is None
    store.last_used("one")
    (store.folder / "profiles.state").write_text("garbage", encoding="utf-8")
    assert store.last_used() is None
    with pytest.raises(ProfileError):
        store.last_used("  ")


def test_store_on_a_missing_folder_is_empty_until_first_save(tmp_path, busy):
    s = ProfileStore(tmp_path / "not" / "there" / "yet")
    assert s.list() == [] and not s.exists("x") and s.last_used() is None
    s.save("x", build_profile(busy, "x"))
    assert s.list() == ["x"]


def test_default_folder_uses_localappdata_and_is_created(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    f = profiles.default_folder()
    assert f == tmp_path / "local" / "VoxMIDI" / "profiles" and f.is_dir()
    assert ProfileStore().folder == f


# --------------------------------------------------------------------------- size

def test_size_of_the_biggest_profile(tmp_path, capsys):
    big = busy_engine(triggers=8, takes=12)
    assert sum(len(t.clips) for t in big.trigger_bank.triggers) == 96
    prof = build_profile(big, "Full kit")
    s = ProfileStore(tmp_path / "p")
    s.save("Full kit", prof)
    size = (s.folder / profiles._filename("Full kit")).stat().st_size
    small = ProfileStore(tmp_path / "q")
    small.save("empty", build_profile(Engine(), "empty"))
    small_size = (small.folder / profiles._filename("empty")).stat().st_size
    with capsys.disabled():
        print(f"\n[profile size] 8 triggers x 12 takes: {size / 1024:.0f} KiB; empty profile: {small_size / 1024:.1f} KiB")
    assert size < 600 * 1024
    assert small_size < 8 * 1024
    e = Engine()
    apply_profile(e, s.load("Full kit"))
    assert e.trigger_bank.to_dict() == big.trigger_bank.to_dict()
