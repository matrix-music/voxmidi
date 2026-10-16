"""Edge cases for keys: scales, custom scales, key detection and auto key.

Audio goes through the real Engine with a fake sounddevice and RecordingPorts; windows get a temporary
QSettings ini and trigger folder. Run with -s to see the measurements.
"""

from __future__ import annotations

import os
import random
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from voxmidi.audio.analyzer import KeySettings
from voxmidi.audio.engine import Engine, EngineConfig, EngineState, _distinct_note_sets
from voxmidi.dsp.autokey import AutoKeyPolicy
from voxmidi.dsp.keydetect import KeyDetector, KeySuggestion
from voxmidi.dsp.notes import NOTE_NAMES, midi_to_hz
from voxmidi.dsp.scales import CUSTOM, SCALE_NAMES, SCALES, note_mask, pitch_class_mask, snap

from .synth import SR, silence, sing, voice
from .test_engine import (RealtimeFeeder, check_paired, engines, feed, install_sd,  # noqa: F401
                          note_ons, started, wait_for)
from .test_ui_smoke import (_custom_of, _fake_detection_state, _make_window, _recorder,  # noqa: F401
                            _release_holds, qapp)

REPORT: dict = {}

SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Textbook interval sets, written out independently of voxmidi.dsp.scales.
THEORY = {
    "Chromatic": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    "Major": [0, 2, 4, 5, 7, 9, 11],
    "Natural minor": [0, 2, 3, 5, 7, 8, 10],
    "Harmonic minor": [0, 2, 3, 5, 7, 8, 11],
    "Melodic minor": [0, 2, 3, 5, 7, 9, 11],
    "Dorian": [0, 2, 3, 5, 7, 9, 10],
    "Phrygian": [0, 1, 3, 5, 7, 8, 10],
    "Lydian": [0, 2, 4, 6, 7, 9, 11],
    "Mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "Locrian": [0, 1, 3, 5, 6, 8, 10],
    "Major pentatonic": [0, 2, 4, 7, 9],
    "Minor pentatonic": [0, 3, 5, 7, 10],
    "Blues": [0, 3, 5, 6, 7, 10],
    "Whole tone": [0, 2, 4, 6, 8, 10],
}


def names_of(root: int, scale: str) -> list[str]:
    return [SHARP[(root + s) % 12] for s in THEORY[scale]]


def mask_tuple(root, scale, custom=None):
    return tuple(bool(v) for v in pitch_class_mask(root, scale, custom))


# =========================================================================== 1. scales

def test_scale_list_is_spec_complete():
    assert len(SCALE_NAMES) >= 15 and SCALE_NAMES[-1] == CUSTOM == "Custom"
    assert len(set(SCALE_NAMES)) == len(SCALE_NAMES)
    spec = ["chromatic", "major", "natural minor", "harmonic minor", "melodic minor", "dorian", "phrygian",
            "lydian", "mixolydian", "locrian", "major pentatonic", "minor pentatonic", "blues", "whole tone"]
    have = [n.lower() for n in SCALES]
    for want in spec:
        assert want in have, f"spec scale {want!r} missing from {have}"
    assert set(SCALES) == set(THEORY), set(SCALES) ^ set(THEORY)
    assert SHARP == list(NOTE_NAMES)


@pytest.mark.parametrize("scale", list(THEORY))
def test_scale_notes_match_theory_for_all_roots(scale):
    for root in range(12):
        got = pitch_class_mask(root, scale)
        assert got.dtype == bool and got.shape == (12,)
        want = np.zeros(12, dtype=bool)
        for s in THEORY[scale]:
            want[(root + s) % 12] = True
        assert np.array_equal(got, want), f"{SHARP[root]} {scale}: {np.flatnonzero(got)} != {np.flatnonzero(want)}"
        assert got[root], f"{SHARP[root]} {scale} must contain its own root"


def test_scale_worked_examples_by_note_name():
    def spelled(root, scale):
        m = pitch_class_mask(root, scale)
        # list starting from the root, in ascending order
        return [SHARP[(root + i) % 12] for i in range(12) if m[(root + i) % 12]]
    assert spelled(2, "Dorian") == ["D", "E", "F", "G", "A", "B", "C"]
    assert spelled(6, "Major pentatonic") == ["F#", "G#", "A#", "C#", "D#"]
    assert spelled(9, "Blues") == ["A", "C", "D", "D#", "E", "G"]
    assert spelled(0, "Whole tone") == ["C", "D", "E", "F#", "G#", "A#"]
    assert spelled(9, "Harmonic minor") == ["A", "B", "C", "D", "E", "F", "G#"]
    assert spelled(9, "Melodic minor") == ["A", "B", "C", "D", "E", "F#", "G#"]
    assert spelled(4, "Phrygian") == ["E", "F", "G", "A", "B", "C", "D"]
    assert spelled(5, "Lydian") == ["F", "G", "A", "B", "C", "D", "E"]
    assert spelled(7, "Mixolydian") == ["G", "A", "B", "C", "D", "E", "F"]
    assert spelled(11, "Locrian") == ["B", "C", "D", "E", "F", "G", "A"]


def test_modes_are_rotations_of_major():
    major = THEORY["Major"]
    for i, mode in enumerate(["Major", "Dorian", "Phrygian", "Lydian", "Mixolydian", "Natural minor", "Locrian"]):
        start = major[i]
        rot = sorted((s - start) % 12 for s in major)
        assert list(SCALES[mode]) == rot, mode


def test_custom_mask_is_absolute_and_validated():
    c = (True, False, True, False, True, False, False, True, False, True, False, False)
    for root in (0, 5, 11):   # root is ignored for Custom
        assert tuple(pitch_class_mask(root, CUSTOM, c)) == c
    with pytest.raises(ValueError):
        pitch_class_mask(0, CUSTOM, None)
    with pytest.raises(ValueError):
        pitch_class_mask(0, CUSTOM, (True,) * 11)
    with pytest.raises(ValueError):
        pitch_class_mask(0, CUSTOM, (True,) * 13)
    with pytest.raises(ValueError):
        pitch_class_mask(0, "No such scale")


def test_note_mask_and_snap_semantics():
    pc = pitch_class_mask(0, "Major")
    nm = note_mask(pc)
    assert nm.shape == (128,) and nm[60] and not nm[61] and nm[0] and nm[120] and not nm[121]
    nm2 = note_mask(pc, muted_pcs=[4], muted_notes=[60, 200, -1])
    assert not nm2[64] and not nm2[76] and not nm2[4 + 12 * 9] and nm2[62] and not nm2[60] and nm2[72]
    # exact tie goes to the lower note; off-tie goes to the nearest
    assert snap(61.0, nm) == 60, "exact tie goes to the lower note"
    assert snap(61.2, nm) == 62 and snap(60.6, nm) == 60 and snap(60.4, nm) == 60
    assert snap(64.5, nm) == 64, "E/F tie goes to the lower note"
    only80 = np.zeros(128, dtype=bool)
    only80[80] = True
    assert snap(60.0, only80) is None, "nothing within an octave -> None"
    assert snap(69.0, only80) == 80
    assert snap(68.0, only80) == 80
    assert snap(80.0, np.zeros(128, dtype=bool)) is None
    assert snap(-0.1, nm) is None and snap(128.0, nm) is None and snap(float("nan"), nm) is None
    assert snap(127.4, nm) == 127 and snap(127.9, nm) == 127      # pc 7 (G) is allowed


def test_snap_exhaustive_matches_bruteforce():
    rng = np.random.default_rng(7)
    for _ in range(200):
        allowed = rng.random(128) < rng.choice([0.05, 0.2, 0.5, 1.0])
        m = float(rng.uniform(0, 127.99))
        got = snap(m, allowed)
        cands = [n for n in range(128) if allowed[n] and abs(n - m) <= 12.0 + 1e-9]
        if not cands:
            assert got is None or abs(got - m) <= 12.5, (m, got)
            continue
        d = min(abs(n - m) for n in cands)
        best = {n for n in cands if abs(abs(n - m) - d) < 1e-9}
        assert got in best, (m, got, best)


# =========================================================================== 2. snapping through the Engine

def phrase(midis, dur=0.30, gap=0.12, lead=0.10):
    parts = [silence(lead)]
    for m in midis:
        parts += [voice(midi_to_hz(m), dur), silence(gap)]
    return np.concatenate(parts)


def nearest_set(m: float, allowed: np.ndarray) -> set[int]:
    cands = [(abs(n - m), n) for n in range(128) if allowed[n] and abs(n - m) <= 12.0]
    if not cands:
        return set()
    d = min(c[0] for c in cands)
    return {n for dd, n in cands if abs(dd - d) < 1e-6}


KEYS_FOR_SNAP = {
    "C major": KeySettings(0, "Major"),
    "D dorian": KeySettings(2, "Dorian"),
    "F# major pentatonic": KeySettings(6, "Major pentatonic"),
    "A blues": KeySettings(9, "Blues"),
    "Eb whole tone": KeySettings(3, "Whole tone"),
    "C D E G A custom": KeySettings(0, CUSTOM, _custom_of(0, 2, 4, 7, 9)),
    "single note G custom": KeySettings(0, CUSTOM, _custom_of(7)),
}


def _set_and_wait(eng, key):
    eng.set_key(key)
    want = tuple(bool(v) for v in key.custom) if key.custom else None
    assert wait_for(lambda: eng.snapshot().key_scale == key.scale and eng.snapshot().key_custom == want
                    and eng.snapshot().key_root == key.root, 2.0), eng.snapshot()


@pytest.mark.parametrize("name", list(KEYS_FOR_SNAP))
def test_engine_snaps_to_key(name, install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    key = KEYS_FOR_SNAP[name]
    _set_and_wait(eng, key)
    allowed = key.allowed()
    for offset in (0.0, 0.30):
        inputs = [m + offset for m in range(55, 72)]
        i0 = len(port.messages)
        feed(eng, cb, phrase(inputs))
        ons = [m.note for m in port.messages[i0:] if m.type == "note_on"]
        assert len(ons) == len(inputs), f"{name} +{offset}: {len(ons)} note-ons for {len(inputs)} sung notes: {ons}"
        for sung, out in zip(inputs, ons):
            assert allowed[out], f"{name}: sung {sung} output disallowed note {out}"
            want = nearest_set(sung, allowed)
            assert out in want, f"{name}: sung {sung} -> {out}, nearest allowed {sorted(want)}"
    eng.stop()
    check_paired(port.messages)


def test_engine_muted_pc_never_output_and_notes_still_come_out(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    eng.set_auto_key(False)
    eng.set_mutes(muted_pcs={4, 11})
    assert wait_for(lambda: eng.snapshot().muted_pcs == frozenset({4, 11}), 1.0)
    inputs = list(range(52, 77))
    feed(eng, cb, phrase(inputs))
    ons = [m.note for m in port.messages if m.type == "note_on"]
    assert len(ons) == len(inputs), ons
    assert all(n % 12 not in (4, 11) for n in ons), f"muted pc sounded: {[n for n in ons if n % 12 in (4, 11)]}"
    assert {n % 12 for n in ons} == set(range(12)) - {4, 11}
    eng.stop()
    check_paired(port.messages)


def test_engine_muted_single_note_blocked_but_same_pc_other_octave_plays(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    eng.set_auto_key(False)
    eng.set_mutes(muted_notes={64})
    assert wait_for(lambda: eng.snapshot().muted_notes == frozenset({64}), 1.0)
    feed(eng, cb, phrase([52, 64, 76, 64, 52, 76]))
    ons = [m.note for m in port.messages if m.type == "note_on"]
    assert len(ons) == 6 and 64 not in ons, ons
    assert ons[0] == 52 and ons[2] == 76 and ons[4] == 52 and ons[5] == 76, ons   # E3 / E5 untouched
    assert ons[1] in (63, 65) and ons[3] in (63, 65), ons                          # E4 moved to a neighbour
    eng.stop()
    check_paired(port.messages)


def test_engine_mutes_combine_with_key(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    k = KeySettings(2, "Dorian", None, frozenset({2}), frozenset({69}))   # D dorian, D muted, A4 muted
    _set_and_wait(eng, k)
    assert wait_for(lambda: eng.snapshot().muted_pcs == frozenset({2}), 1.0)
    feed(eng, cb, phrase(list(range(55, 80))))
    ons = [m.note for m in port.messages if m.type == "note_on"]
    allowed = k.allowed()
    assert ons and all(allowed[n] for n in ons), [n for n in ons if not allowed[n]]
    assert all(n % 12 != 2 for n in ons) and 69 not in ons
    eng.stop()
    check_paired(port.messages)


def test_engine_everything_muted_is_silent_and_safe(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    eng.set_mutes(muted_pcs=set(range(12)))
    assert wait_for(lambda: len(eng.snapshot().muted_pcs) == 12, 1.0)
    feed(eng, cb, phrase([57, 60, 64]))
    assert note_ons(port.messages) == []
    assert eng.snapshot().error == "" and eng.running
    eng.set_mutes()   # unmute: notes come back
    assert wait_for(lambda: eng.snapshot().muted_pcs == frozenset(), 1.0)
    feed(eng, cb, phrase([57]))
    assert [m.note for m in port.messages if m.type == "note_on"] == [57]
    eng.stop()
    check_paired(port.messages)


# =========================================================================== 3. auto key end to end

def melody(tonic: int, steps, n: int = 30, seed: int = 0, span: int = 14):
    """Tonic-weighted random walk on a scale: starts and ends on the tonic, returns to it often."""
    rng = random.Random(seed)
    pool = sorted({tonic + s + 12 * o for s in steps for o in (0, 1) if tonic + s + 12 * o <= tonic + span})
    weight = {p: (5 if p == tonic else 3 if p == tonic + 12 else 2 if (p - tonic) % 12 == 7 else 1) for p in pool}
    out, cur = [tonic], tonic
    while len(out) < n - 1:
        if len(out) % 5 == 4:
            cur = tonic
        else:
            near = [p for p in pool if p != cur and abs(p - cur) <= 5]
            cur = rng.choices(near, weights=[weight[p] for p in near])[0]
        out.append(cur)
    out.append(tonic)
    return out


def melody_full(tonic: int, steps, seed: int = 0, lo: int = -5, hi: int = 14):
    """Like melody(), but every scale degree is sung at least 3 times (a real tune uses its
    characteristic notes), the tonic is sung most, and each note is placed in the octave
    nearest to the previous one. Starts and ends on the tonic."""
    rng = random.Random(seed)
    bag = [s for s in steps for _ in range(3)] + [0] * 4 + [7 % 12] * 2 if 7 in steps else         [s for s in steps for _ in range(3)] + [0] * 4
    rng.shuffle(bag)
    out, prev = [tonic], tonic
    for sdeg in bag:
        cands = [tonic + sdeg + 12 * o for o in (-1, 0, 1) if lo <= sdeg + 12 * o <= hi]
        cur = min(cands, key=lambda c: (abs(c - prev), c))
        if cur == prev:
            alts = [c for c in cands if c != prev]
            if alts:
                cur = alts[0]
        out.append(cur)
        prev = cur
    out.append(tonic)
    return out


AUTO_CASES = {
    # name: (generating root, scale, tonic midi, seed, core?)
    "E minor": (4, "Natural minor", 52, 11, True),
    "Bb major": (10, "Major", 58, 12, True),
    "D dorian": (2, "Dorian", 50, 13, True),
    "A minor pentatonic": (9, "Minor pentatonic", 57, 14, True),
    "G harmonic minor": (7, "Harmonic minor", 55, 15, False),
    "F lydian": (5, "Lydian", 53, 16, False),
}

LEAD = 0.2


def state_problems(s: EngineState) -> list[str]:
    bad = []
    sg = s.key_suggestions
    if len(sg) > 5:
        bad.append(f"{len(sg)} suggestions (>5)")
    sets = [tuple(pitch_class_mask(x.root, x.scale)) for x in sg]
    if len(set(sets)) != len(sets):
        bad.append("duplicate note sets in " + str([(x.root, x.scale) for x in sg]))
    scores = [x.score for x in sg]
    if any(b > a + 1e-12 for a, b in zip(scores, scores[1:])):
        bad.append(f"not best-first: {scores}")
    for x in sg:
        if not isinstance(x, KeySuggestion) or not (0.0 <= x.confidence <= 1.0) or x.scale in ("Chromatic", CUSTOM):
            bad.append(f"bad suggestion {x}")
        if not 0 <= x.root < 12:
            bad.append(f"bad root {x}")
    h = s.key_histogram
    if len(h) != 12 or any(v < 0 for v in h):
        bad.append(f"bad histogram {h}")
    elif s.key_voiced_s > 0 and abs(sum(h) - 1.0) > 1e-6:
        bad.append(f"histogram sums to {sum(h)} with voiced {s.key_voiced_s}")
    elif s.key_voiced_s == 0 and any(h):
        bad.append(f"histogram not zero with voiced 0: {h}")
    return bad


def run_auto(eng, cb, audio, lead=LEAD):
    feeder = RealtimeFeeder(cb, audio)
    t0 = time.perf_counter()
    feeder.start()
    last = (eng.snapshot().key_root, eng.snapshot().key_scale)
    transitions, problems, states = [], [], 0
    while not feeder.done.is_set():
        s = eng.snapshot()
        k = (s.key_root, s.key_scale)
        if k != last:
            transitions.append((time.perf_counter() - t0 - lead, s.key_voiced_s, k))
            last = k
        if states % 5 == 0:
            problems += state_problems(s)
        states += 1
        time.sleep(0.01)
    feeder.join()
    time.sleep(0.8)
    s = eng.snapshot()
    problems += state_problems(s)
    k = (s.key_root, s.key_scale)
    if k != last:
        transitions.append((None, s.key_voiced_s, k))
    return transitions, problems, s


AUTO_RESULTS: dict = {}


@pytest.mark.parametrize("variant", ["full", "sparse"])
@pytest.mark.parametrize("name", list(AUTO_CASES))
def test_auto_key_locks_and_reports(name, variant, install_sd, engines):
    """full = every scale degree sung >= 3 times; sparse = a random walk that may barely touch the
    scale's characteristic notes (informational: how auto key behaves on weakly-defined tunes)."""
    root, scale, tonic, seed, core = AUTO_CASES[name]
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    assert eng.snapshot().auto_key is True
    notes = (melody_full(tonic, SCALES[scale], seed=seed) if variant == "full"
             else melody(tonic, SCALES[scale], seed=seed))
    audio = np.concatenate([silence(LEAD), sing(notes, 0.32, legato=False, vibrato_cents=25, detune_cents=10.0,
                                                seed=seed), silence(0.3)])
    transitions, problems, s = run_auto(eng, cb, audio)
    eng.stop()
    gen_set = mask_tuple(root, scale)
    if transitions:
        t_wall, voiced, k = transitions[0]
        locked = f"{SHARP[k[0]]} {k[1]}"
        match = mask_tuple(*k) == gen_set
    else:
        t_wall = voiced = None
        k = None
        locked = None
        match = False
    final = (s.key_root, s.key_scale)
    key_ = f"{name}|{variant}"
    AUTO_RESULTS[key_] = dict(n_notes=len(notes), lock_wall_s=None if t_wall is None else round(t_wall, 2),
                              lock_voiced_s=None if voiced is None else round(voiced, 2),
                              locked=locked, note_set_match=match, n_transitions=len(transitions),
                              final=f"{SHARP[final[0]]} {final[1]}", core=core,
                              transitions=[(None if a is None else round(a, 2), round(b, 2), f"{SHARP[c[0]]} {c[1]}")
                                           for a, b, c in transitions],
                              top_suggestion=[(SHARP[x.root], x.scale, round(x.score, 3), round(x.confidence, 2))
                                              for x in s.key_suggestions[:3]])
    REPORT[f"auto:{key_}"] = AUTO_RESULTS[key_]
    print(f"AUTO {key_}: {AUTO_RESULTS[key_]}")
    assert not problems, f"state invariants broken: {problems[:5]}"
    # auto key may re-key at most once after the first lock
    assert len(transitions) <= 2, f"{name}: {len(transitions)} key changes: {AUTO_RESULTS[key_]['transitions']}"
    assert eng.snapshot().auto_key is True
    check_paired(port.messages, name)
    assert midi.held == frozenset()
    pw = [m.pitch for m in port.messages if m.type == "pitchwheel"]
    assert not pw or pw[-1] == 0


def test_auto_key_note_set_matches_for_at_least_three_of_four():
    core = {n.split("|")[0]: r for n, r in AUTO_RESULTS.items() if r["core"] and n.endswith("|full")}
    sparse = {n.split("|")[0]: (r["locked"], r["note_set_match"]) for n, r in AUTO_RESULTS.items()
              if r["core"] and n.endswith("|sparse")}
    REPORT["auto_sparse_summary"] = sparse
    if len(core) < 4:
        pytest.skip(f"needs the four core auto-key runs first (have {sorted(core)})")
    ok = [n for n, r in core.items() if r["note_set_match"]]
    bad = {n: (r["locked"], r["final"]) for n, r in core.items() if not r["note_set_match"]}
    REPORT["auto_core_match"] = f"{len(ok)}/4 matched; misses: {bad}"
    print(f"AUTO note-set matches: {len(ok)}/4; misses {bad}")
    assert len(ok) >= 3, f"only {len(ok)}/4 locked the right note set; misses {bad}"
    late = {n: r["lock_voiced_s"] for n, r in core.items() if r["lock_voiced_s"] is None or r["lock_voiced_s"] > 8}
    assert not late, f"slow or no lock: {late}"


def test_user_key_pick_stops_auto_key_forever(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    # user picks BEFORE any singing, then sings a melody in a different key for 12 s
    eng.set_key(KeySettings(0, "Major"))
    assert wait_for(lambda: eng.snapshot().auto_key is False, 1.0)
    notes = melody_full(52, SCALES["Natural minor"], seed=21)
    audio = np.concatenate([silence(0.2), sing(notes, 0.32, legato=False, vibrato_cents=25, seed=21), silence(0.3)])
    transitions, problems, s = run_auto(eng, cb, audio)
    assert transitions == [] and (s.key_root, s.key_scale, s.auto_key) == (0, "Major", False), (transitions, s.key_scale)
    assert s.key_suggestions, "detector should keep suggesting"
    assert not problems, problems[:3]

    # user picks AFTER auto locked
    eng.set_auto_key(True)
    eng.reset_key_detection()
    eng.set_key(KeySettings(0, "Chromatic"))     # user pick of Chromatic also turns auto off
    assert wait_for(lambda: eng.snapshot().auto_key is False and eng.snapshot().key_scale == "Chromatic", 1.0)
    eng.stop()
    check_paired(port.messages)


def test_user_pick_after_auto_lock_is_never_overridden(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    notes = melody_full(50, SCALES["Dorian"], seed=31)
    a1 = np.concatenate([silence(0.2), sing(notes, 0.32, legato=False, vibrato_cents=25, seed=31), silence(0.2)])
    transitions, _, s = run_auto(eng, cb, a1)
    assert transitions, "auto key never locked"
    picked = KeySettings(7, "Mixolydian")
    eng.set_key(picked)
    assert wait_for(lambda: (eng.snapshot().key_root, eng.snapshot().key_scale) == (7, "Mixolydian"), 1.0)
    notes2 = melody_full(57, SCALES["Minor pentatonic"], seed=32)     # a clearly different key
    a2 = np.concatenate([silence(0.2), sing(notes2, 0.32, legato=False, vibrato_cents=25, seed=32), silence(0.3)])
    t2, _, s2 = run_auto(eng, cb, a2)
    assert t2 == [] and (s2.key_root, s2.key_scale, s2.auto_key) == (7, "Mixolydian", False), (t2, s2.auto_key)
    eng.stop()
    check_paired(port.messages)


# =========================================================================== 4. suggestions / detector invariants

def test_keydetector_unit_invariants():
    det = KeyDetector(30.0)
    assert det.suggestions(5) == [] and not det.pc_histogram().any() and det.voiced_seconds == 0
    det.add(float("nan"), 0.1)
    det.add(60.0, 0.0)
    det.add(60.0, -1.0)
    assert det.voiced_seconds == 0 and not det.pc_histogram().any()
    rng = random.Random(1)
    for _ in range(600):
        det.add(60 + rng.choice([0, 2, 4, 5, 7, 9, 11, 0, 0, 7]) + rng.uniform(-0.1, 0.1), 0.0107)
    h = det.pc_histogram()
    assert abs(h.sum() - 1.0) < 1e-9 and (h >= 0).all()
    assert h.argmax() == 0
    allc = det.suggestions(1000)
    assert len(allc) == 12 * (len(SCALES) - 1), len(allc)       # every root x every scale but Chromatic
    assert all(a.score >= b.score for a, b in zip(allc, allc[1:]))
    assert all(0.0 <= a.confidence <= 1.0 for a in allc)
    assert all(a.scale not in ("Chromatic", CUSTOM) for a in allc)
    assert mask_tuple(allc[0].root, allc[0].scale) == mask_tuple(0, "Major"), (allc[0].root, allc[0].scale)
    shown = _distinct_note_sets(allc, 5)
    assert len(shown) == 5 and shown[0] == allc[0]
    assert len({mask_tuple(x.root, x.scale) for x in shown}) == 5
    # ordering of the shown subset follows the raw ranking
    idx = [allc.index(x) for x in shown]
    assert idx == sorted(idx)
    # a distinct-set pass over a list with n larger than distinct sets available just returns them all
    assert len(_distinct_note_sets(allc[:2], 5)) <= 2
    det.reset()
    assert det.voiced_seconds == 0 and not det.pc_histogram().any() and det.suggestions(5) == []


def test_keydetector_decay_forgets_old_key():
    det = KeyDetector(5.0)
    for _ in range(1000):
        det.add(60.0 + random.choice([0, 4, 7]), 0.01)       # C major triad for 10 s
    for _ in range(3000):
        det.add(66.0 + random.choice([0, 3, 7]), 0.01)       # F# minor triad for 30 s
    h = det.pc_histogram()
    assert h[6] + h[9] + h[1] > 0.9, h


def test_autokey_policy_never_returns_chromatic_or_custom_and_resets():
    pol = AutoKeyPolicy(0.5)
    s = [KeySuggestion(2, "Dorian", 0.8, 0.9), KeySuggestion(0, "Major", 0.5, 0.9)]
    outs = [pol.update(s, 5.0, None) for _ in range(4)]
    assert outs[:1] == [None] and (2, "Dorian") in outs
    assert pol.update([], 9.0, None) is None
    assert pol.update(s, 5.0, (2, "Dorian")) is None
    assert pol.update(s, 5.0, (2, CUSTOM)) is None      # first call only starts the hold


def test_engine_suggestions_and_reset(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    notes = melody_full(52, SCALES["Natural minor"], seed=41)
    audio = np.concatenate([silence(0.2), sing(notes, 0.32, legato=False, vibrato_cents=25, seed=41), silence(0.2)])
    transitions, problems, s = run_auto(eng, cb, audio)
    assert not problems, problems[:5]
    assert 1 <= len(s.key_suggestions) <= 5
    assert s.key_voiced_s > 3.0 and abs(sum(s.key_histogram) - 1.0) < 1e-6
    top = s.key_suggestions[0]
    REPORT["suggestions_e_minor"] = [(SHARP[x.root], x.scale, round(x.score, 3), round(x.confidence, 2))
                                     for x in s.key_suggestions]
    print("SUGGESTIONS", REPORT["suggestions_e_minor"], "histogram",
          [round(v, 2) for v in s.key_histogram])
    # the dominant sung pitch classes are really the E-minor ones
    h = np.array(s.key_histogram)
    assert h[[4, 7, 11]].sum() > 0.4, h
    eng.reset_key_detection()
    assert wait_for(lambda: eng.snapshot().key_voiced_s == 0.0 and not any(eng.snapshot().key_histogram)
                    and eng.snapshot().key_suggestions == (), 2.0), eng.snapshot().key_histogram
    time.sleep(0.7)
    s2 = eng.snapshot()
    assert s2.key_voiced_s == 0.0 and s2.key_suggestions == () and not any(s2.key_histogram)
    assert (s2.key_root, s2.key_scale) == (s.key_root, s.key_scale), "reset_key_detection must not change the key"
    assert s2.auto_key is True
    eng.stop()
    check_paired(port.messages)


# =========================================================================== 5. custom scale through the engine

def _ons_since(port, i0):
    return [m.note for m in port.messages[i0:] if m.type == "note_on"]


def test_custom_scale_only_those_notes_come_out(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    c = _custom_of(1, 3, 6, 8, 10)          # the black keys
    eng.set_key(KeySettings(5, CUSTOM, c))   # root 5 must be ignored
    assert wait_for(lambda: eng.snapshot().key_scale == CUSTOM, 1.0)
    s = eng.snapshot()
    assert s.key_custom == c and s.auto_key is False and all(isinstance(v, bool) for v in s.key_custom)
    feed(eng, cb, phrase(list(range(55, 73))))
    ons = _ons_since(port, 0)
    assert len(ons) == 18 and all(c[n % 12] for n in ons), ons
    eng.stop()
    check_paired(port.messages)


def test_custom_accepts_list_and_int_flags_and_reports_bools(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    started(eng, fake)
    eng.set_key(KeySettings(0, CUSTOM, [1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0]))
    assert wait_for(lambda: eng.snapshot().key_scale == CUSTOM, 1.0)
    assert eng.snapshot().key_custom == _custom_of(0, 2, 4, 7, 9)
    eng.stop()


@pytest.mark.parametrize("running", [True, False])
def test_custom_rejections_leave_key_untouched(running, install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    if running:
        started(eng, fake)
    base = KeySettings(2, "Dorian", None, frozenset({1}), frozenset({60}))
    eng.set_key(base)
    eng.set_auto_key(True)    # to see that a rejected set_key also does not turn auto off
    assert wait_for(lambda: eng.snapshot().key_scale == "Dorian" and eng.snapshot().auto_key, 1.0)
    before = eng.snapshot()
    bad = {
        "custom=None": KeySettings(0, CUSTOM, None),
        "all False": KeySettings(0, CUSTOM, (False,) * 12),
        "11 flags": KeySettings(0, CUSTOM, (True,) * 11),
        "13 flags": KeySettings(0, CUSTOM, (True,) * 13),
        "empty": KeySettings(0, CUSTOM, ()),
        "unknown scale": KeySettings(0, "Nope"),
    }
    failures = []
    for label, k in bad.items():
        eng.set_key(base)                      # restore, so one accepted bad key cannot hide the next
        eng.set_auto_key(True)
        assert wait_for(lambda: eng.snapshot().key_scale == "Dorian" and eng.snapshot().auto_key, 1.0)
        try:
            eng.set_key(k)
        except ValueError:
            pass
        except Exception as exc:  # wrong exception type
            failures.append(f"{label}: raised {type(exc).__name__}: {exc}")
        else:
            failures.append(f"{label}: set_key accepted it silently")
        time.sleep(0.05)
        after = eng.snapshot()
        if (after.key_root, after.key_scale, after.key_custom) != (before.key_root, before.key_scale, before.key_custom):
            failures.append(f"{label}: key changed to {(after.key_root, after.key_scale, after.key_custom)}")
        if not after.auto_key:
            failures.append(f"{label}: auto key was switched off by a rejected set_key")
            eng.set_auto_key(True)
            time.sleep(0.05)
        if after.error:
            failures.append(f"{label}: state.error = {after.error!r}")
    assert not failures, failures
    if running:
        eng.stop()


def test_all_false_custom_keyed_with_mutes_does_not_wedge_engine(install_sd, engines):
    """Defence in depth: if an empty custom ever reaches the engine internals it is
    rejected there too (scales.pitch_class_mask refuses it):
    the engine stays up, keeps the previous key and reports the rejection."""
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    before = (eng.snapshot().key_root, eng.snapshot().key_scale)
    eng._call(lambda: eng._apply_key(KeySettings(0, CUSTOM, (False,) * 12)))
    assert wait_for(lambda: "setting rejected" in eng.snapshot().error, 1.0)
    assert (eng.snapshot().key_root, eng.snapshot().key_scale) == before and eng.running
    feed(eng, cb, phrase([57, 60]))
    assert note_ons(port.messages)  # still playing in the previous key
    eng.stop()


def test_set_mutes_keeps_custom_notes(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    c = _custom_of(0, 2, 4, 7, 9)
    eng.set_key(KeySettings(0, CUSTOM, c))
    eng.set_mutes(muted_pcs={4}, muted_notes={74})
    assert wait_for(lambda: eng.snapshot().muted_pcs == frozenset({4}), 1.0)
    s = eng.snapshot()
    assert s.key_scale == CUSTOM and s.key_custom == c and s.auto_key is False
    assert eng.key.custom == c
    feed(eng, cb, phrase(list(range(60, 80))))
    ons = _ons_since(port, 0)
    assert all(n % 12 in (0, 2, 7, 9) and n != 74 for n in ons), ons
    assert {n % 12 for n in ons} == {0, 2, 7, 9}
    # un-muting brings E back, custom still intact
    eng.set_mutes()
    assert wait_for(lambda: eng.snapshot().muted_pcs == frozenset(), 1.0)
    s = eng.snapshot()
    assert s.key_custom == c and s.key_scale == CUSTOM
    i0 = len(port.messages)
    feed(eng, cb, phrase([64, 74]))
    assert _ons_since(port, i0) == [64, 74]
    eng.stop()
    check_paired(port.messages)


def test_custom_survives_reset_detection_and_auto_toggle_bookkeeping(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    started(eng, fake)
    c = _custom_of(2, 5, 9)
    eng.set_key(KeySettings(0, CUSTOM, c))
    eng.reset_key_detection()
    eng.set_mutes(muted_pcs={5})
    assert wait_for(lambda: eng.snapshot().muted_pcs == frozenset({5}), 1.0)
    s = eng.snapshot()
    assert s.key_custom == c and s.key_scale == CUSTOM and s.auto_key is False
    eng.stop()


# =========================================================================== 6. UI

def _kt_rows_text(kt, root):
    kt.root_combo.blockSignals(True)
    kt.root_combo.setCurrentIndex(root)
    kt.root_combo.blockSignals(False)
    kt._refresh_scale_texts()
    return {n: kt.scale_items[n].text(1) for n in SCALE_NAMES}


def test_ui_key_tab_lists_15_scales_with_notes_for_root_d(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    kt = win.key_tab
    assert win.tabs.tabText(2) == "Key"
    assert [kt.scale_list.topLevelItem(i).text(0) for i in range(kt.scale_list.topLevelItemCount())] == list(SCALE_NAMES)
    assert len(SCALE_NAMES) == 15
    texts = _kt_rows_text(kt, 2)
    for name in THEORY:
        assert texts[name] == " ".join(names_of(2, name)), (name, texts[name])
    assert texts["Dorian"] == "D E F G A B C"
    assert texts["Custom"] != "" and set(texts["Custom"].split()) <= set(SHARP)
    # and for a root with sharps
    texts = _kt_rows_text(kt, 6)
    assert texts["Major pentatonic"] == "F# G# A# C# D#"
    assert texts["Blues"] == "F# A B C C# E"
    win.close()
    win.deleteLater()


def test_ui_selecting_each_scale_sends_that_key(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    calls = _recorder(engine)
    kt = win.key_tab
    kt.root_combo.blockSignals(True)
    kt.root_combo.setCurrentIndex(2)
    kt.root_combo.blockSignals(False)
    win._set_mutes({1}, {60})
    previous = None
    for name in SCALE_NAMES:
        if kt.scale_list.currentItem() is kt.scale_items[name]:   # make sure the selection really changes
            other = kt.scale_items["Blues" if name != "Blues" else "Major"]
            kt.scale_list.blockSignals(True)
            kt.scale_list.setCurrentItem(other)
            kt.scale_list.blockSignals(False)
        n0 = len([c for c in calls if c[0] == "set_key"])
        kt.scale_list.setCurrentItem(kt.scale_items[name])
        ks = [c[1] for c in calls if c[0] == "set_key"]
        assert len(ks) == n0 + 1, f"{name}: expected one set_key, got {len(ks) - n0}"
        k = ks[-1]
        assert k.scale == name, (name, k.scale)
        assert set(k.muted_pcs) == {1} and set(k.muted_notes) == {60}, f"{name}: mutes lost"
        if name == CUSTOM:
            want = mask_tuple(2, previous) if previous in THEORY else None
            assert k.custom is not None and tuple(k.custom) == want, f"Custom prefill {k.custom} != {previous} on D"
        else:
            assert k.root == 2 and k.custom is None
            assert np.array_equal(k.allowed(), note_mask(np.array(mask_tuple(2, name)), {1}, {60}))
        previous = name
    win.close()
    win.deleteLater()


def test_ui_root_change_applies_selected_scale_but_not_while_custom(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    calls = _recorder(engine)
    kt = win.key_tab
    kt.scale_list.setCurrentItem(kt.scale_items["Mixolydian"])
    kt.root_combo.setCurrentIndex(7)
    k = [c[1] for c in calls if c[0] == "set_key"][-1]
    assert (k.root, k.scale) == (7, "Mixolydian")
    kt.scale_list.setCurrentItem(kt.scale_items[CUSTOM])
    n = len([c for c in calls if c[0] == "set_key"])
    kt.root_combo.setCurrentIndex(3)
    assert len([c for c in calls if c[0] == "set_key"]) == n, "root change must not touch a Custom key"
    win.close()
    win.deleteLater()


def test_ui_custom_editor_prefill_toggles_and_last_note(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    kt = win.key_tab
    kt.root_combo.setCurrentIndex(2)
    kt.scale_list.setCurrentItem(kt.scale_items["Dorian"])
    assert all(not b.isEnabled() for b in kt.custom_buttons)
    dorian = mask_tuple(2, "Dorian")
    assert tuple(b.isChecked() for b in kt.custom_buttons) == dorian      # shows the applied key's notes
    kt.custom_buttons[3].click()                                             # disabled: nothing happens
    assert engine.snapshot().key_scale == "Dorian" and not kt.custom_buttons[3].isChecked()

    kt.scale_list.setCurrentItem(kt.scale_items[CUSTOM])
    assert all(b.isEnabled() for b in kt.custom_buttons)
    st = engine.snapshot()
    assert st.key_scale == CUSTOM and st.key_custom == dorian and engine.auto_key is False
    assert tuple(b.isChecked() for b in kt.custom_buttons) == dorian
    assert win.key_label.text() == "Custom"
    assert kt.scale_items[CUSTOM].text(1) == "D E F G A B C" or kt.scale_items[CUSTOM].text(1) == "C D E F G A B"

    # toggle every note, one at a time, each toggle reaches the engine
    want = list(dorian)
    for pc in (3, 6, 8, 10, 3):
        kt.custom_buttons[pc].click()
        want[pc] = not want[pc]
        assert engine.snapshot().key_custom == tuple(want), pc
        assert tuple(b.isChecked() for b in kt.custom_buttons) == tuple(want)
        assert list(win.wheel._mask) == want and list(win.piano._allowed[:12]) == want
    # reduce to one note: the last one cannot go off
    for pc in range(12):
        if pc != 9 and kt.custom_buttons[pc].isChecked():
            kt.custom_buttons[pc].click()
    assert engine.snapshot().key_custom == _custom_of(9)
    calls = _recorder(engine)
    kt.custom_buttons[9].click()
    assert kt.custom_buttons[9].isChecked(), "last note switched off"
    assert calls == [], f"refused toggle still reached the engine: {calls}"
    assert engine.key.custom == _custom_of(9)
    assert kt.scale_items[CUSTOM].text(1) == "A"
    # and it can go back on elsewhere, then off again
    kt.custom_buttons[0].click()
    assert [c for c in calls if c[0] == "set_key"][-1][1].custom == _custom_of(0, 9)
    assert settings.value("key_scale", type=str) == CUSTOM
    win.grab()
    win.close()
    win.deleteLater()


def test_ui_custom_pick_from_chromatic_and_after_custom_keeps_notes(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    kt = win.key_tab
    kt.scale_list.setCurrentItem(kt.scale_items[CUSTOM])          # from whatever the window starts with
    s = engine.snapshot()
    assert s.key_scale == CUSTOM and s.key_custom is not None and any(s.key_custom)
    kt.custom_buttons[1].click() if not s.key_custom[1] else None
    kt.scale_list.setCurrentItem(kt.scale_items["Major"])
    kt.scale_list.setCurrentItem(kt.scale_items[CUSTOM])          # re-entering Custom: copy of C major (root 0)
    assert engine.snapshot().key_custom == mask_tuple(kt.root_combo.currentIndex(), "Major")
    win.close()
    win.deleteLater()


def test_ui_detection_widgets_follow_state_and_hide_extra_rows(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    kt = win.key_tab
    _release_holds(win)
    calls = _recorder(engine)
    st = _fake_detection_state()
    engine.snapshot = lambda: st
    win._poll()
    assert calls == []
    assert tuple(kt.histogram._hist) == tuple(float(v) for v in st.key_histogram)
    vis = [r for r in kt.rows if not r.isHidden()]
    assert [(r.root, r.scale) for r in vis] == [(s.root, s.scale) for s in st.key_suggestions]
    for r, s in zip(vis, st.key_suggestions):
        assert r.name_label.text() == f"{SHARP[s.root]} {s.scale}"
        assert r.notes_label.text() == " ".join(names_of(s.root, s.scale))
        assert r.fit_label.text() == f"{int(round(s.score * 100))}%"
    assert kt.heard_label.text() == "Heard 7.3 s of singing" and kt.empty_label.isHidden()
    # fewer suggestions: surplus rows hide
    st2 = _fake_detection_state(key_suggestions=st.key_suggestions[:2], key_voiced_s=9.0)
    engine.snapshot = lambda: st2
    win._poll()
    assert [not r.isHidden() for r in kt.rows] == [True, True, False, False, False]
    assert kt.heard_label.text() == "Heard 9.0 s of singing"
    # more again
    engine.snapshot = lambda: st
    win._poll()
    assert [not r.isHidden() for r in kt.rows] == [True] * 5
    # histogram of all zeros / short / garbage does not crash and renders
    for h in ((0.0,) * 12, (0.5, 0.5), tuple([1 / 12] * 12)):
        kt.histogram.set_data(h, np.ones(12, dtype=bool))
        kt.histogram.resize(380, 150)
        kt.histogram.grab()
    kt.histogram.set_data((0.1,) * 12, np.ones(5, dtype=bool))      # wrong-size mask falls back
    kt.histogram.grab()
    # empty state
    engine.snapshot = lambda: EngineState(auto_key=True)
    win._poll()
    assert all(r.isHidden() for r in kt.rows) and not kt.empty_label.isHidden()
    assert calls == []
    win.grab()
    win.close()
    win.deleteLater()


def test_ui_every_suggestion_apply_sets_exactly_that_key_and_turns_auto_off(qapp, tmp_path):
    for i in range(5):
        win, engine, _ = _make_window(tmp_path)
        kt = win.key_tab
        _release_holds(win)
        st = _fake_detection_state()
        real_snapshot = engine.snapshot
        engine.snapshot = lambda st=st: st
        win._poll()
        assert win.auto_check.isChecked() and kt.auto_check.isChecked()
        want = st.key_suggestions[i]
        win._set_mutes({5}, {40})
        sent = []
        orig = engine.set_key
        engine.set_key = lambda k, orig=orig, sent=sent: (sent.append(k), orig(k))
        assert not kt.rows[i].isHidden()
        kt.rows[i].apply_btn.click()
        assert len(sent) == 1, f"row {i}: {len(sent)} set_key calls"
        k = sent[0]
        assert (k.root, k.scale) == (want.root, want.scale), f"row {i}: sent {(k.root, k.scale)} want {(want.root, want.scale)}"
        assert k.custom is None and set(k.muted_pcs) == {5} and set(k.muted_notes) == {40}
        assert not win.auto_check.isChecked() and not kt.auto_check.isChecked()
        assert engine.auto_key is False
        assert (engine.key.root, engine.key.scale) == (want.root, want.scale)
        st_real = real_snapshot()
        assert (st_real.key_root, st_real.key_scale, st_real.auto_key) == (want.root, want.scale, False)
        assert win.key_label.text() == f"{SHARP[want.root]} {want.scale}"
        assert kt.now_label.text() == f"{SHARP[want.root]} {want.scale}"
        assert list(win.wheel._mask) == list(pitch_class_mask(want.root, want.scale))
        # the next poll with a stale auto-on echo must not undo the user's pick (hold window)
        win._poll()
        assert win.key_label.text() == f"{SHARP[want.root]} {want.scale}" and not win.auto_check.isChecked()
        win.close()
        win.deleteLater()


def test_ui_play_tab_key_label_shows_custom(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    kt = win.key_tab
    kt.scale_list.setCurrentItem(kt.scale_items["Major"])
    kt.scale_list.setCurrentItem(kt.scale_items[CUSTOM])
    assert win.key_label.text() == "Custom" and "Fixed key" in win.key_status.text()
    # the engine echoes the custom key back: label stays Custom, Play-tab combos untouched
    _release_holds(win)
    win._poll()
    assert win.key_label.text() == "Custom" and not win.auto_check.isChecked()
    assert win.scale_combo.currentText() != CUSTOM
    # a custom key reported by the engine (e.g. loaded at start up)
    engine.snapshot = lambda: EngineState(key_root=0, key_scale=CUSTOM, key_custom=_custom_of(0, 3, 7),
                                          auto_key=False)
    win._poll()
    assert win.key_label.text() == "Custom"
    assert list(win.wheel._mask) == list(_custom_of(0, 3, 7))
    assert kt.now_label.text() == "Custom: C D# G"
    win.grab()
    win.close()
    win.deleteLater()


def test_ui_play_tab_quick_picker_still_drives_key_tab(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    calls = _recorder(engine)
    win.root_combo.setCurrentIndex(9)
    win.scale_combo.setCurrentText("Harmonic minor")
    k = [c[1] for c in calls if c[0] == "set_key"][-1]
    assert (k.root, k.scale) == (9, "Harmonic minor")
    kt = win.key_tab
    assert kt.root_combo.currentIndex() == 9 and kt.scale_list.currentItem() is kt.scale_items["Harmonic minor"]
    assert tuple(b.isChecked() for b in kt.custom_buttons) == mask_tuple(9, "Harmonic minor")
    win.close()
    win.deleteLater()


# =========================================================================== 7. key changes never leave stuck notes / bend

def pitchwheels(messages, channel=None):
    return [m.pitch for m in messages if m.type == "pitchwheel" and (channel is None or m.channel == channel)]


def last_pw(messages, channel=0):
    pw = pitchwheels(messages, channel)
    return pw[-1] if pw else 0


def force_auto(eng):
    """Make the real auto-key apply path fire on demand: the policy is replaced by one that
    returns whatever the test queued; everything after the policy (apply, tracker release,
    bend recentring) is the real engine code."""
    queue_: list = []
    eng._autokey.update = lambda *a, **k: queue_.pop(0) if queue_ else None
    return queue_


def sound_bent_note(eng, cb, port, midi, hz_note=57, cents=30.0):
    eng.set_bend(True, "trubend", 2)
    eng.set_auto_key(True)
    feed(eng, cb, np.concatenate([silence(0.05), voice(midi_to_hz(hz_note + cents / 100.0), 0.5)]))
    assert wait_for(lambda: midi.held == frozenset({(0, hz_note)}), 1.0), f"note never sounded: {midi.held}"
    assert wait_for(lambda: abs(last_pw(port.messages)) > 200, 1.0), pitchwheels(port.messages)[-5:]


def _scn_auto(key):
    def go(eng, q):
        q.append(key)
        assert wait_for(lambda: eng.snapshot().key_scale == "Custom" or (eng.snapshot().key_root, eng.snapshot().key_scale) == key, 2.0)
    return go


def _scn_set(k):
    def go(eng, q):
        eng.set_key(k)
    return go


def _scn_mute_pc(pcs):
    return lambda eng, q: eng.set_mutes(muted_pcs=pcs)


def _scn_mute_note(notes):
    return lambda eng, q: eng.set_mutes(muted_notes=notes)


STUCK_SCENARIOS = {
    # name: (action, KeySettings describing the allowed notes afterwards)
    "auto -> C natural minor (excludes A)": (_scn_auto((0, "Natural minor")), KeySettings(0, "Natural minor")),
    "auto -> A minor pentatonic (keeps A)": (_scn_auto((9, "Minor pentatonic")), KeySettings(9, "Minor pentatonic")),
    "auto -> F# blues (excludes A)": (_scn_auto((6, "Blues")), KeySettings(6, "Blues")),
    "user -> C natural minor": (_scn_set(KeySettings(0, "Natural minor")), KeySettings(0, "Natural minor")),
    "user -> Custom C D E G (excludes A)": (_scn_set(KeySettings(0, CUSTOM, _custom_of(0, 2, 4, 7))),
                                            KeySettings(0, CUSTOM, _custom_of(0, 2, 4, 7))),
    "user -> Custom only A#": (_scn_set(KeySettings(0, CUSTOM, _custom_of(10))), KeySettings(0, CUSTOM, _custom_of(10))),
    "user -> Custom keeping A": (_scn_set(KeySettings(0, CUSTOM, _custom_of(9, 0))),
                                 KeySettings(0, CUSTOM, _custom_of(9, 0))),
    "mute pc 9": (_scn_mute_pc({9}), KeySettings(0, "Chromatic", None, frozenset({9}))),
    "mute note 57": (_scn_mute_note({57}), KeySettings(0, "Chromatic", None, frozenset(), frozenset({57}))),
    "mute all 12 pcs": (_scn_mute_pc(set(range(12))), KeySettings(0, "Chromatic", None, frozenset(range(12)))),
}


@pytest.mark.parametrize("name", list(STUCK_SCENARIOS))
def test_key_change_while_note_sounding_leaves_no_stuck_note_or_bend(name, install_sd, engines):
    action, after_key = STUCK_SCENARIOS[name]
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    q = force_auto(eng)
    sound_bent_note(eng, cb, port, midi)
    action(eng, q)
    time.sleep(0.15)
    i_after = len(port.messages)
    # keep singing the same (30 cents sharp) A3 after the change, then a different note, then stop singing
    feed(eng, cb, np.concatenate([voice(midi_to_hz(57.30), 0.5), silence(0.15), voice(midi_to_hz(62.2), 0.4),
                                  silence(0.3)]))
    allowed = after_key.allowed()
    # note-ons caused by the post-change audio (and by the change itself) must obey the new key
    bad = [m.note for m in port.messages[i_after:] if m.type == "note_on" and not allowed[m.note]]
    assert not bad, f"{name}: note-on of a now-disallowed note {bad}"
    eng.stop()
    msgs = port.messages
    check_paired(msgs, name)
    assert midi.held == frozenset()
    assert last_pw(msgs, 0) == 0, f"{name}: bend left at {last_pw(msgs, 0)}, tail {pitchwheels(msgs)[-4:]}"
    assert eng.snapshot().error == ""


def test_excluding_key_releases_the_sounding_note_immediately(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    sound_bent_note(eng, cb, port, midi)
    eng.set_key(KeySettings(0, CUSTOM, _custom_of(0, 2, 4, 7)))
    assert wait_for(lambda: (0, 57) not in midi.held, 1.0), "note 57 still held after a key that excludes A"
    assert wait_for(lambda: last_pw(port.messages) == 0, 1.0), \
        f"pitch wheel not recentred after the key change released the note: {pitchwheels(port.messages)[-4:]}"
    eng.stop()
    check_paired(port.messages)


def test_key_change_storm_while_singing(install_sd, engines):
    """User keys (incl. Custom), mutes and forced auto-key changes fired at random while a
    chromatic phrase is sung with TruBend; afterwards nothing may be stuck."""
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    q = force_auto(eng)
    eng.set_bend(True, "trubend", 2)
    rnd = random.Random(5)
    notes = [rnd.randint(52, 72) + rnd.choice([0.0, 0.3, -0.3]) for _ in range(22)]
    parts = [silence(0.1)]
    for m in notes:
        parts += [voice(midi_to_hz(m), rnd.uniform(0.18, 0.4)), silence(rnd.uniform(0.0, 0.1))]
    audio = np.concatenate(parts + [silence(0.3)])
    feeder = RealtimeFeeder(cb, audio)
    feeder.start()
    customs = [_custom_of(0, 4, 7), _custom_of(1), _custom_of(0, 2, 3, 5, 7, 8, 10), _custom_of(*range(12)),
               _custom_of(9, 10)]
    n = 0
    t_end = time.perf_counter() + audio.shape[0] / SR
    while not feeder.done.is_set() and time.perf_counter() < t_end + 1:
        pick = rnd.randrange(6)
        if pick == 0:
            eng.set_key(KeySettings(rnd.randrange(12), rnd.choice(list(SCALES))))
        elif pick == 1:
            eng.set_key(KeySettings(0, CUSTOM, rnd.choice(customs)))
        elif pick == 2:
            eng.set_mutes(rnd.sample(range(12), rnd.randrange(0, 5)), rnd.sample(range(48, 80), rnd.randrange(0, 4)))
        elif pick == 3:
            eng.set_auto_key(True)
            q.append((rnd.randrange(12), rnd.choice([s for s in SCALES if s != "Chromatic"])))
        elif pick == 4:
            eng.set_mutes()
        else:
            eng.reset_key_detection()
        n += 1
        time.sleep(rnd.uniform(0.01, 0.08))
    feeder.join(timeout=10)
    assert feeder.done.is_set()
    eng.stop()
    msgs = port.messages
    check_paired(msgs, "storm")
    assert midi.held == frozenset()
    assert eng.snapshot().error == "", eng.snapshot().error
    assert all(last_pw(msgs, ch) == 0 for ch in range(16)), {ch: last_pw(msgs, ch) for ch in range(16)}
    print(f"STORM: {n} key commands, {len(note_ons(msgs))} note-ons, {len(pitchwheels(msgs))} pitchwheels")


def test_real_auto_key_change_while_bent_note_held_is_clean(install_sd, engines):
    """Natural scenario: lock a key by singing, then keep holding an out-of-key bent note while
    the real policy decides whether to move. Whatever it does, nothing may be stuck."""
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    eng.set_bend(True, "trubend", 2)
    notes = melody_full(48, SCALES["Major"], seed=51)
    hold = voice(midi_to_hz(61.3), 9.0)      # C# held 30 cents sharp for 9 s, far from C major
    audio = np.concatenate([silence(0.2), sing(notes, 0.32, legato=False, vibrato_cents=25, seed=51),
                            silence(0.1), hold, silence(0.3)])
    transitions, problems, s = run_auto(eng, cb, audio)
    REPORT["natural_held_note_transitions"] = [(None if a is None else round(a, 2), round(b, 2), f"{SHARP[c[0]]} {c[1]}")
                                               for a, b, c in transitions]
    print("HELD-NOTE auto transitions", REPORT["natural_held_note_transitions"])
    eng.stop()
    check_paired(port.messages, "natural")
    assert midi.held == frozenset()
    assert last_pw(port.messages, 0) == 0
    assert not problems, problems[:4]


def test_zz_print_report():
    for k, v in REPORT.items():
        print("REPORT", k, v)


# A numpy array as KeySettings.custom must not crash Engine._apply_key.
@pytest.mark.parametrize("running", [True, False])
def test_custom_given_as_numpy_array_is_accepted(running, install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    if running:
        started(eng, fake)
    eng.set_key(KeySettings(0, CUSTOM, np.array(_custom_of(0, 4, 7))))
    assert wait_for(lambda: eng.snapshot().key_scale == CUSTOM, 1.0), eng.snapshot().error
    assert eng.snapshot().key_custom == _custom_of(0, 4, 7)
    assert eng.snapshot().error == ""
    if running:
        eng.stop()
