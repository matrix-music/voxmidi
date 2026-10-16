"""Edge cases for triggers: training, classification, velocity and timing through the real Engine.

Uses a fake sounddevice and RecordingPorts; never opens an audio device or MIDI port and never
touches %LOCALAPPDATA%. Run with -s to see the measurements.
"""

from __future__ import annotations

import functools
import json
import random
import threading
import time

import numpy as np
import pytest

from voxmidi.audio.analyzer import Analyzer
from voxmidi.audio.engine import Engine, EngineConfig
from voxmidi.midi.output import MidiOut, RecordingPort
from voxmidi.triggers.bank import DEFAULT_NOTES, MAX_TAKES, MAX_TRIGGERS, TriggerBank
from voxmidi.triggers.onset import OnsetDetector
from voxmidi.triggers.processor import TAKE, TRAIN_DONE, TRIG_OFF, TRIG_ON, TriggerProcessor

from .synth import SR, hits, percussion, silence, sing, voice
from .test_engine import (BLOCK, RealtimeFeeder, check_paired, drain, engines,  # noqa: F401
                          feed, install_sd, started, wait_for)

HOP = 128
HOP_MS = 1000.0 * HOP / SR
KINDS3 = ("kick", "snare", "hihat")
KINDS5 = ("kick", "snare", "hihat", "clap", "click")
NOTE5 = {"kick": 36, "snare": 38, "hihat": 42, "clap": 39, "click": 37}
NOTE3 = {"kick": 36, "snare": 38, "hihat": 42}


def say(msg: str) -> None:
    print(f"[p3] {msg}")


# --------------------------------------------------------------------------- helpers

def run_an(an: Analyzer, x: np.ndarray, hop: int = HOP):
    """Hop-by-hop; returns [(sample index at the END of the hop, event)] for trigger events."""
    out = []
    for i in range(0, len(x) - hop + 1, hop):
        for e in an.process(x[i:i + hop]):
            if e[0] in (TRIG_ON, TRIG_OFF, TAKE, TRAIN_DONE):
                out.append((i + hop, e))
    return out


def build_an(sr: int = SR, kinds=KINDS5, notes=NOTE5, seed: int = 1, window_ms: float = 8.0):
    """Analyzer + bank with one trigger per kind, each trained with 12 hits through the processor."""
    bank = TriggerBank(sr, window_ms=window_ms)
    proc = TriggerProcessor(bank, sr)
    an = Analyzer(sr, triggers=proc)
    an.set_pitch_enabled(False)
    rng = np.random.default_rng(seed)
    ids = {}
    for k in kinds:
        tid = bank.add(k, notes[k])
        ids[k] = tid
        bank.start_training(tid)
        run_an(an, hits([k] * MAX_TAKES, rng, sr=sr)[0])
        assert len(bank.get(tid).clips) == MAX_TAKES and bank.training_id is None, k
    return an, bank, proc, ids


@functools.lru_cache(maxsize=None)
def trained_dict(kinds=KINDS3, seed: int = 1, sr: int = SR, window_ms: float = 8.0) -> str:
    """JSON text of a trained bank (cached: training through the processor costs a few seconds)."""
    notes = {**NOTE5}
    _, bank, _, _ = build_an(sr, kinds, notes, seed, window_ms)
    return json.dumps(bank.to_dict())


def load_cached(eng: Engine, kinds=KINDS3, seed: int = 1) -> dict:
    eng.trigger_bank.load_dict(json.loads(trained_dict(kinds, seed)))
    eng._refresh_triggers()
    return {t.name: t.id for t in eng.trigger_bank.triggers}


def gap_audio(rng, gap):
    return silence(rng.uniform(*gap), SR, -70.0, seed=int(rng.integers(1 << 30)))


def play(eng, cb, port, kinds, rng, gap=(0.25, 0.45), amp=None, sr=SR):
    """Feed one hit at a time; returns, per hit, the list of (channel, note, velocity) note-ons it caused."""
    obs = []
    for k in kinds:
        n0 = len(port.messages)
        feed(eng, cb, np.concatenate([percussion(k, rng, sr, amp), gap_audio(rng, gap)]))
        obs.append([(m.channel, m.note, m.velocity) for m in port.messages[n0:] if m.type == "note_on"])
    return obs


def ons_of(port, channel=None):
    return [(m.channel, m.note, m.velocity) for m in port.messages
            if m.type == "note_on" and (channel is None or m.channel == channel)]


def train_through_engine(eng, cb, tid, kind, rng, n=MAX_TAKES, gap=(0.2, 0.3), expect_counts=True):
    eng.start_training(tid)
    assert eng.snapshot().training_id == tid
    for i in range(1, n + 1):
        feed(eng, cb, np.concatenate([percussion(kind, rng), gap_audio(rng, gap)]))
        if i < MAX_TAKES and expect_counts:
            assert wait_for(lambda: eng.snapshot().training_takes == i, 1.0), \
                f"{kind}: take {i} never reached state.training_takes (={eng.snapshot().training_takes})"
    return


def new_engine(install_sd, engines, config=None, pitch=False):
    fake = install_sd()
    eng, port, midi = engines(config)
    cb = started(eng, fake)
    if not pitch:
        eng.set_pitch_enabled(False)
    return eng, port, midi, cb, fake


def start_engine_with_bank(install_sd, engines, kinds=KINDS3, seed=1, config=None, pitch=False):
    eng, port, midi, cb, fake = new_engine(install_sd, engines, config, pitch)
    ids = load_cached(eng, kinds, seed)
    feed(eng, cb, silence(0.3))
    return eng, port, midi, cb, ids


def accuracy_report(kinds, obs, notes, ch=9):
    correct = wrong = missed = extra = 0
    for k, o in zip(kinds, obs):
        o = [x for x in o if x[0] == ch]
        if not o:
            missed += 1
        elif o[0][1] == notes[k]:
            correct += 1
        else:
            wrong += 1
        extra += max(0, len(o) - 1)
    return correct, wrong, missed, extra


# =========================================================================== 1. end to end

def test_end_to_end_training_and_90_hit_pattern_through_the_real_engine(install_sd, engines):
    eng, port, midi, cb, fake = new_engine(install_sd, engines)
    assert eng.snapshot().trigger_channel == 9 and eng.config.trigger_channel == 9
    ids = {k: eng.add_trigger(k) for k in KINDS3}
    assert all(i is not None for i in ids.values())
    assert [t.note for t in eng.snapshot().triggers] == [36, 38, 42]  # spec defaults

    rng = np.random.default_rng(100)
    feed(eng, cb, silence(0.3))
    for k in KINDS3:
        eng.start_training(ids[k])
        st = eng.snapshot()
        assert st.training_id == ids[k] and st.training_takes == 0
        for i in range(1, MAX_TAKES + 1):
            feed(eng, cb, np.concatenate([percussion(k, rng), gap_audio(rng, (0.2, 0.3))]))
            if i < MAX_TAKES:
                assert wait_for(lambda: eng.snapshot().training_takes == i, 1.0), (k, i, eng.snapshot().training_takes)
                assert eng.snapshot().training_id == ids[k]
        assert wait_for(lambda: eng.snapshot().training_id is None, 1.0), "training did not end by itself at 12 takes"
        info = next(t for t in eng.snapshot().triggers if t.id == ids[k])
        assert info.takes == MAX_TAKES
    # training must not have produced any note
    assert [m for m in port.messages if m.type == "note_on"] == []
    assert eng.snapshot().trigger_warnings == ()

    pattern = list(rng.choice(KINDS3, 90))
    obs = play(eng, cb, port, pattern, rng)
    c, w, m, e = accuracy_report(pattern, obs, NOTE3)
    acc = c / len(pattern)
    say(f"E2E 90 hits kick/snare/hihat: {c} correct, {w} wrong, {m} missed, {e} extra -> {acc * 100:.1f}%")
    assert acc >= 0.95, (c, w, m, e)
    assert e == 0

    st = eng.snapshot()
    assert st.trigger_hits >= c
    eng.stop()
    msgs = [x for x in port.messages if x.type in ("note_on", "note_off")]
    assert {x.channel for x in msgs} == {9}, "trigger notes must be on the trigger channel only"
    assert [x for x in msgs if x.channel == 0] == []
    assert len([x for x in msgs if x.type == "note_on"]) == c + w + e
    check_paired(port.messages)
    assert midi.held == frozenset()
    # velocity sanity: 1..127, never 0 on a note_on
    assert all(1 <= x.velocity <= 127 for x in msgs if x.type == "note_on")


# =========================================================================== 2. spec items

def test_default_notes_and_max_eight_triggers_via_engine(install_sd, engines):
    eng, port, midi, cb, _ = new_engine(install_sd, engines)
    ids = [eng.add_trigger() for _ in range(MAX_TRIGGERS)]
    assert all(i is not None for i in ids)
    assert [t.note for t in eng.snapshot().triggers] == [36, 38, 42, 46, 49, 51, 39, 45]
    assert tuple(DEFAULT_NOTES[:4]) == (36, 38, 42, 46)
    assert eng.add_trigger() is None
    assert len(eng.snapshot().triggers) == MAX_TRIGGERS
    # deleting one frees a slot, and the freed default note is reused
    eng.remove_trigger(ids[1])  # note 38
    assert len(eng.snapshot().triggers) == MAX_TRIGGERS - 1
    new = eng.add_trigger()
    assert new is not None and eng.trigger_bank.get(new).note == 38
    # ids are never reused for a different trigger while others live
    assert new not in [i for i in ids if i != ids[1] and i is not None]
    # explicit note, clamped to 0..127 by update
    eng.set_trigger(new, note=300)
    assert eng.trigger_bank.get(new).note == 127
    eng.set_trigger(new, note=-5)
    assert eng.trigger_bank.get(new).note == 0
    with pytest.raises(ValueError):
        eng.set_trigger(new, velocity_mode="loud")


def test_training_is_one_pass_of_up_to_12_takes_and_stops_itself(install_sd, engines):
    eng, port, midi, cb, _ = new_engine(install_sd, engines)
    tid = eng.add_trigger("snare")
    rng = np.random.default_rng(5)
    feed(eng, cb, silence(0.3))
    eng.start_training(tid)
    seen = []
    for i in range(15):
        feed(eng, cb, np.concatenate([percussion("snare", rng), gap_audio(rng, (0.15, 0.25))]))
        st = eng.snapshot()
        seen.append((st.training_id, next(t.takes for t in st.triggers if t.id == tid)))
    assert seen[11][1] == 12 and seen[11][0] is None, seen[11]
    assert all(s == (tid, i + 1) for i, s in enumerate(seen[:11])), seen[:11]
    assert [s for s in seen[12:]] == [(None, 12)] * 3, "takes kept growing past 12 / training did not stop"
    assert len(eng.trigger_bank.get(tid).clips) == 12
    # hits 1..12 were takes (silent); hits 13..15 came after training ended and are ordinary hits
    assert len(ons_of(port)) == 3 and {n for _, n, _ in ons_of(port)} == {36}, ons_of(port)
    play_obs = play(eng, cb, port, ["snare"] * 5, rng)
    assert sum(1 for o in play_obs if o and o[0][1] == 36) >= 4


def test_stop_training_midway_keeps_the_takes_so_far(install_sd, engines):
    eng, port, midi, cb, _ = new_engine(install_sd, engines)
    tid = eng.add_trigger("kick")
    rng = np.random.default_rng(6)
    feed(eng, cb, silence(0.3))
    eng.start_training(tid)
    for _ in range(5):
        feed(eng, cb, np.concatenate([percussion("kick", rng), gap_audio(rng, (0.15, 0.25))]))
    assert wait_for(lambda: eng.snapshot().training_takes == 5)
    eng.stop_training()
    st = eng.snapshot()
    assert st.training_id is None and st.triggers[0].takes == 5
    # more hits after stop_training are NOT takes
    feed(eng, cb, np.concatenate([percussion("kick", rng), gap_audio(rng, (0.15, 0.25))]))
    assert eng.snapshot().triggers[0].takes == 5


def test_retrain_replaces_old_takes_clear_empties_delete_removes(install_sd, engines):
    eng, port, midi, cb, ids = start_engine_with_bank(install_sd, engines)
    bank = eng.trigger_bank
    rng = np.random.default_rng(7)
    snare = ids["snare"]
    before = [c.copy() for c in bank.get(snare).clips]
    assert len(before) == 12

    # Retrain: takes are dropped the moment training starts, then refill
    eng.start_training(snare)
    st = eng.snapshot()
    assert st.training_id == snare and st.training_takes == 0
    assert next(t.takes for t in st.triggers if t.id == snare) == 0
    assert bank.get(snare).peaks_db == []
    for _ in range(4):
        feed(eng, cb, np.concatenate([percussion("snare", rng), gap_audio(rng, (0.15, 0.25))]))
    assert wait_for(lambda: eng.snapshot().training_takes == 4)
    now = bank.get(snare).clips
    assert len(now) == 4
    for c in now:  # none of the old takes survived
        assert not any(c.shape == b.shape and np.array_equal(c, b) for b in before)
    eng.stop_training()
    # Restart training twice in a row: still starts from zero
    eng.start_training(snare)
    eng.start_training(snare)
    assert eng.snapshot().training_takes == 0 and len(bank.get(snare).clips) == 0
    eng.stop_training()

    # Retrain a different trigger while one is mid-training: switches target
    eng.start_training(ids["kick"])
    eng.start_training(ids["hihat"])
    assert eng.snapshot().training_id == ids["hihat"]
    # the kick's takes were wiped by start_training(kick) as documented
    eng.stop_training()

    # Clear empties (and a hit of that sound no longer fires that note)
    load_cached(eng)
    ids = {t.name: t.id for t in bank.triggers}
    eng.clear_trigger(ids["kick"])
    st = eng.snapshot()
    assert next(t.takes for t in st.triggers if t.id == ids["kick"]) == 0
    assert any(t.id == ids["kick"] for t in st.triggers), "clear must keep the trigger itself"
    obs = play(eng, cb, port, ["kick"] * 6, rng)
    assert all(36 not in [x[1] for x in o] for o in obs), f"cleared kick still fires note 36: {obs}"

    # Delete removes
    eng.remove_trigger(ids["snare"])
    assert all(t.id != ids["snare"] for t in eng.snapshot().triggers)
    obs = play(eng, cb, port, ["snare"] * 6, rng)
    assert all(38 not in [x[1] for x in o] for o in obs), f"deleted snare still fires: {obs}"
    # clearing/removing unknown ids is harmless
    eng.clear_trigger(9999)
    eng.remove_trigger(9999)
    eng.set_trigger(9999, name="x")
    eng.start_training(9999)
    assert eng.snapshot().training_id is None
    eng.stop()
    check_paired(port.messages)


def test_clear_and_remove_the_trigger_being_trained_end_training(install_sd, engines):
    eng, port, midi, cb, _ = new_engine(install_sd, engines)
    a = eng.add_trigger("a")
    eng.start_training(a)
    eng.remove_trigger(a)
    assert eng.snapshot().training_id is None and eng.snapshot().triggers == ()
    b = eng.add_trigger("b")
    eng.start_training(b)
    eng.clear_trigger(b)  # clear while recording: stays recording or stops, but must be consistent
    st = eng.snapshot()
    assert st.training_id in (None, b)
    assert st.training_takes == 0


def test_velocity_dynamic_is_monotonic_in_loudness_and_fixed_is_127(install_sd, engines):
    eng, port, midi, cb, ids = start_engine_with_bank(install_sd, engines)
    rng = np.random.default_rng(8)
    base = {k: percussion(k, rng, amp=1.0) for k in KINDS3}
    levels = [0.08, 0.15, 0.3, 0.5, 0.8]
    res = {}
    for k in KINDS3:
        vel = []
        for a in levels:
            n0 = len(port.messages)
            feed(eng, cb, np.concatenate([base[k] * a, gap_audio(rng, (0.25, 0.3))]))
            got = [m for m in port.messages[n0:] if m.type == "note_on"]
            vel.append(got[0].velocity if got else None)
        res[k] = vel
        say(f"dynamic velocity {k} at amps {levels}: {vel}")
        assert None not in vel, f"{k}: a hit at some level was not detected/classified: {vel}"
        assert all(vel[i] < vel[i + 1] for i in range(len(vel) - 1)), f"{k}: not strictly monotonic {vel}"
        assert 1 <= min(vel) and max(vel) <= 127
    # fixed mode
    for k in KINDS3:
        eng.set_trigger(ids[k], velocity_mode="fixed")
        for a in (0.1, 0.4, 0.9):
            n0 = len(port.messages)
            feed(eng, cb, np.concatenate([base[k] * a, gap_audio(rng, (0.25, 0.3))]))
            got = [m.velocity for m in port.messages[n0:] if m.type == "note_on"]
            assert got == [127], (k, a, got)
    # and back to dynamic
    eng.set_trigger(ids["snare"], velocity_mode="dynamic")
    n0 = len(port.messages)
    feed(eng, cb, np.concatenate([base["snare"] * 0.08, gap_audio(rng, (0.25, 0.3))]))
    assert [m.velocity for m in port.messages[n0:] if m.type == "note_on"][0] < 127
    # clipping loud input stays in range
    n0 = len(port.messages)
    feed(eng, cb, np.concatenate([np.clip(base["snare"] * 3.0, -1, 1), gap_audio(rng, (0.25, 0.3))]))
    v = [m.velocity for m in port.messages[n0:] if m.type == "note_on"]
    assert v and 1 <= v[0] <= 127
    eng.stop()
    check_paired(port.messages)


def test_confusion_warning_when_two_triggers_trained_on_the_same_sound(install_sd, engines):
    eng, port, midi, cb, _ = new_engine(install_sd, engines)
    a, b = eng.add_trigger("snare A"), eng.add_trigger("snare B")
    rng = np.random.default_rng(11)
    feed(eng, cb, silence(0.3))
    for tid in (a, b):
        eng.start_training(tid)
        for _ in range(12):
            feed(eng, cb, np.concatenate([percussion("snare", rng), gap_audio(rng, (0.15, 0.25))]))
    w = eng.snapshot().trigger_warnings
    say(f"confusion warnings for identical sounds: {w}")
    assert len(w) == 1 and {w[0][0], w[0][1]} == {a, b} and w[0][2] > 0.15
    # fixing it: retrain B on something different clears the warning
    eng.start_training(b)
    for _ in range(12):
        feed(eng, cb, np.concatenate([percussion("hihat", rng), gap_audio(rng, (0.15, 0.25))]))
    assert eng.snapshot().trigger_warnings == (), eng.snapshot().trigger_warnings
    # clear on one side also drops the warning
    eng.start_training(b)
    for _ in range(12):
        feed(eng, cb, np.concatenate([percussion("snare", rng), gap_audio(rng, (0.15, 0.25))]))
    assert eng.snapshot().trigger_warnings
    eng.clear_trigger(b)
    assert eng.snapshot().trigger_warnings == ()
    eng.stop()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_confusion_warning_for_well_separated_triggers(seed):
    _, bank, _, ids = build_an(SR, KINDS3, NOTE3, seed=seed)
    assert bank.warnings == [], f"seed {seed}: {bank.warnings}"
    # also through the engine's published state
    eng = Engine(EngineConfig(), MidiOut(RecordingPort()))
    eng.trigger_bank.load_dict(bank.to_dict())
    eng._refresh_triggers()
    assert eng.snapshot().trigger_warnings == ()


def test_confusion_warning_for_5_class_set_is_reported():
    """Informational: do clap and click (both mid-band noise bursts) get flagged against each other?"""
    _, bank, _, ids = build_an(SR, KINDS5, NOTE5, seed=1)
    inv = {v: k for k, v in ids.items()}
    say(f"5-class confusion warnings: {[(inv[a], inv[b], round(r, 2)) for a, b, r in bank.warnings]}")


# =========================================================================== 3. non-vocal sources

def test_clap_click_kick_triggers_classify_through_engine(install_sd, engines):
    eng, port, midi, cb, _ = new_engine(install_sd, engines)
    kinds = ("clap", "click", "kick")
    ids = {k: eng.add_trigger(k) for k in kinds}
    rng = np.random.default_rng(21)
    feed(eng, cb, silence(0.3))
    for k in kinds:
        train_through_engine(eng, cb, ids[k], k, rng)
    notes = {k: eng.trigger_bank.get(ids[k]).note for k in kinds}
    assert len(set(notes.values())) == 3
    say(f"non-vocal triggers {notes}, warnings {eng.snapshot().trigger_warnings}")
    pattern = list(rng.choice(kinds, 90))
    obs = play(eng, cb, port, pattern, rng)
    c, w, m, e = accuracy_report(pattern, obs, notes)
    say(f"clap/click/kick through engine: {c} correct, {w} wrong, {m} missed, {e} extra -> {100 * c / 90:.1f}%")
    # per-class
    for k in kinds:
        idx = [i for i, p in enumerate(pattern) if p == k]
        ok = sum(1 for i in idx if obs[i] and obs[i][0][1] == notes[k])
        say(f"   {k}: {ok}/{len(idx)}")
    assert c / 90 >= 0.95, (c, w, m, e)
    eng.stop()
    check_paired(port.messages)


# =========================================================================== 4. latency + 5-class accuracy per window

def test_latency_and_five_class_accuracy_per_window():
    an, bank, proc, ids = build_an(SR, KINDS5, NOTE5, seed=1, window_ms=8.0)
    note_kind = {v: k for k, v in NOTE5.items()}
    rows = []
    for w in (4, 6, 8, 12, 20):
        bank.set_window_ms(w)
        rng = np.random.default_rng(1000 + w)  # fresh test audio per window, same distribution
        rng2 = np.random.default_rng(555)       # same TEST audio for every window (fair comparison)
        kinds = list(rng2.permutation(np.repeat(KINDS5, 30)))
        x, truth = hits(kinds, rng2, gap_s=(0.2, 0.4))
        ev = run_an(an, np.concatenate([silence(0.3), x]))
        lead = int(0.3 * SR)
        lat, correct, missed, wrong = [], 0, 0, 0
        used = set()
        for t, k in truth:
            t += lead
            on = [(j, i, e) for j, (i, e) in enumerate(ev) if e[0] == TRIG_ON and t <= i <= t + int(0.06 * SR)]
            if not on:
                missed += 1
                continue
            j, i, e = on[0]
            used.add(j)
            lat.append((i - t) / SR * 1000.0)
            if e[1] == NOTE5[k]:
                correct += 1
            else:
                wrong += 1
        extra = sum(1 for j, (i, e) in enumerate(ev) if e[0] == TRIG_ON and j not in used)
        lat = np.array(lat)
        rows.append((w, np.median(lat), lat.max(), correct, wrong, missed, extra))
        say(f"window {w:>2} ms: latency median {np.median(lat):5.2f} ms  max {lat.max():5.2f} ms | "
            f"5-class {correct}/{len(truth)} = {100 * correct / len(truth):5.1f}% (wrong {wrong}, missed {missed}, extra {extra})")
        assert missed == 0, f"window {w}: {missed} hits produced no trigger at all"
        assert lat.max() <= w + HOP_MS + 1.0, f"window {w}: max latency {lat.max():.2f} ms > {w + HOP_MS + 1.0:.2f}"
        assert extra == 0
        proc.hits = proc.rejected = 0
    # classification quality is what we trade away with a short window: record, require the default (8 ms) is good
    acc8 = next(r for r in rows if r[0] == 8)
    say(f"5-class accuracy by window: " + ", ".join(f"{r[0]}ms={100 * r[3] / 150:.0f}%" for r in rows))
    assert acc8[3] / 150 >= 0.90


def test_onset_to_note_on_is_within_spec_15ms_for_default_window():
    an, bank, proc, ids = build_an(SR, KINDS3, NOTE3, seed=2, window_ms=8.0)
    rng = np.random.default_rng(31)
    x, truth = hits(list(rng.choice(KINDS3, 60)), rng, gap_s=(0.2, 0.4))
    ev = run_an(an, np.concatenate([silence(0.3), x]))
    lead = int(0.3 * SR)
    lat = []
    for t, _ in truth:
        on = [i for i, e in ev if e[0] == TRIG_ON and t + lead <= i <= t + lead + int(0.06 * SR)]
        assert on
        lat.append((on[0] - t - lead) / SR * 1000.0)
    say(f"default-window algorithmic latency: median {np.median(lat):.2f} ms, max {max(lat):.2f} ms (spec <= 15 ms to MIDI out)")
    assert max(lat) <= 15.0 - 3.0, "leaves under 3 ms for the audio driver + MIDI send"


# =========================================================================== 5. no stuck notes

def _fire_and_hold(eng, cb, port, kind="snare", seed=0):
    """Feed just enough of a hit that the note-on has gone out while its note-off is still pending."""
    rng = np.random.default_rng(seed)
    hit = percussion(kind, rng, amp=0.5)
    n0 = len(ons_of(port))
    feed(eng, cb, np.concatenate([silence(0.2), hit[: int(0.025 * SR)]]))
    assert wait_for(lambda: len(ons_of(port)) == n0 + 1, 1.0), "trigger did not fire"
    assert eng.midi.held, "note-off already sent; the scenario needs a pending note"


def test_stuck_notes_disable_triggers_with_a_note_pending(install_sd, engines):
    eng, port, midi, cb, ids = start_engine_with_bank(install_sd, engines)
    _fire_and_hold(eng, cb, port)
    eng.set_triggers_enabled(False)
    assert wait_for(lambda: midi.held == frozenset()), "note stuck after disabling triggers"
    assert eng.snapshot().triggers_enabled is False
    n = len(ons_of(port))
    rng = np.random.default_rng(1)
    play(eng, cb, port, ["snare", "kick"], rng)
    assert len(ons_of(port)) == n, "disabled triggers still fired"
    eng.set_triggers_enabled(True)
    assert wait_for(lambda: eng.snapshot().triggers_enabled)
    obs = play(eng, cb, port, ["snare", "kick"], rng)
    assert all(o for o in obs), "triggers did not come back after re-enabling"
    eng.stop()
    check_paired(port.messages)
    assert midi.held == frozenset()


def test_stuck_notes_disable_between_onset_and_end_of_window(install_sd, engines):
    eng, port, midi, cb, ids = start_engine_with_bank(install_sd, engines)
    rng = np.random.default_rng(2)
    hit = percussion("snare", rng, amp=0.5)
    # 3 ms of the hit: onset seen, window (8 ms) not complete
    feed(eng, cb, np.concatenate([silence(0.2), hit[: int(0.003 * SR)]]))
    eng.set_triggers_enabled(False)
    feed(eng, cb, np.concatenate([hit[int(0.003 * SR):], silence(0.3)]))
    assert ons_of(port) == [], "a hit pending when triggers were disabled still fired"
    eng.stop()
    check_paired(port.messages)


def test_stuck_notes_change_trigger_channel_with_a_note_pending(install_sd, engines):
    eng, port, midi, cb, ids = start_engine_with_bank(install_sd, engines)
    _fire_and_hold(eng, cb, port)
    assert midi.held == {(9, 38)}
    eng.set_trigger_channel(4)
    assert wait_for(lambda: midi.held == frozenset()), "note stuck on the old trigger channel"
    assert any(m.type == "note_off" and m.channel == 9 and m.note == 38 for m in port.messages)
    assert eng.snapshot().trigger_channel == 4
    rng = np.random.default_rng(3)
    play(eng, cb, port, ["snare", "hihat"], rng)
    assert {c for c, _, _ in ons_of(port)[1:]} == {4}, "hits after the channel change are on the wrong channel"
    eng.set_trigger_channel(99)  # clamped
    assert wait_for(lambda: eng.snapshot().trigger_channel == 15)
    eng.stop()
    check_paired(port.messages)
    assert midi.held == frozenset()


def test_stuck_notes_panic_with_a_note_pending(install_sd, engines):
    eng, port, midi, cb, ids = start_engine_with_bank(install_sd, engines)
    _fire_and_hold(eng, cb, port)
    eng.panic()
    assert wait_for(lambda: midi.held == frozenset()), "panic left a trigger note held"
    assert any(m.type == "note_off" and m.note == 38 for m in port.messages)
    # panic must also not leave the processor with a stale note-off that fires later
    n_off = sum(1 for m in port.messages if m.type == "note_off")
    feed(eng, cb, silence(0.3))
    assert sum(1 for m in port.messages if m.type == "note_off") == n_off
    # triggers still work afterwards
    obs = play(eng, cb, port, ["kick"], np.random.default_rng(4))
    assert obs[0] and obs[0][0][1] == 36
    eng.stop()
    check_paired(port.messages)


def test_stuck_notes_stop_and_shutdown_with_a_note_pending(install_sd, engines):
    for how in ("stop", "shutdown"):
        eng, port, midi, cb, ids = start_engine_with_bank(install_sd, engines)
        _fire_and_hold(eng, cb, port)
        getattr(eng, how)()
        check_paired(port.messages, how)
        assert midi.held == frozenset(), how
        assert not eng.running


def test_stuck_notes_stop_then_restart_leaves_no_stale_pending_off(install_sd, engines):
    eng, port, midi, cb, ids = start_engine_with_bank(install_sd, engines)
    _fire_and_hold(eng, cb, port)
    eng.stop()
    n = len(port.messages)
    cb = started(eng, install_sd())
    feed(eng, cb, silence(0.4))
    assert [m for m in port.messages[n:] if m.type in ("note_on", "note_off")] == []
    play(eng, cb, port, ["snare"], np.random.default_rng(5))
    eng.stop()
    check_paired(port.messages)


def test_stuck_notes_remove_or_edit_the_trigger_whose_note_is_pending(install_sd, engines):
    for action in ("remove", "renote", "clear", "retrain"):
        eng, port, midi, cb, ids = start_engine_with_bank(install_sd, engines)
        _fire_and_hold(eng, cb, port)
        snare = ids["snare"]
        if action == "remove":
            eng.remove_trigger(snare)
        elif action == "renote":
            eng.set_trigger(snare, note=60)
        elif action == "clear":
            eng.clear_trigger(snare)
        else:
            eng.start_training(snare)
        # the audio clock moves on: the scheduled note-off must still be sent
        feed(eng, cb, silence(0.3))
        assert wait_for(lambda: midi.held == frozenset()), f"{action}: note stuck"
        assert (9, 38) in [(m.channel, m.note) for m in port.messages if m.type == "note_off"], action
        eng.stop()
        check_paired(port.messages, action)


def test_stuck_notes_random_operations_while_hitting(install_sd, engines):
    """Fuzz: hits interleaved with enable/disable, channel moves, panic, edits; then stop. All paired."""
    eng, port, midi, cb, ids = start_engine_with_bank(install_sd, engines)
    rng = np.random.default_rng(77)
    r = random.Random(77)
    actions = [
        lambda: eng.set_triggers_enabled(r.random() < 0.5),
        lambda: eng.set_trigger_channel(r.randrange(16)),
        lambda: eng.panic(),
        lambda: eng.set_trigger(r.choice(list(ids.values())), note=r.randrange(128)),
        lambda: eng.set_trigger(r.choice(list(ids.values())), velocity_mode=r.choice(["fixed", "dynamic"])),
        lambda: eng.set_trigger_window_ms(r.choice([4, 8, 12, 20])),
        lambda: eng.set_octave(r.choice([-1, 0, 1])),
        lambda: None,
    ]
    for i in range(40):
        k = r.choice(KINDS3)
        hit = percussion(k, rng, amp=0.5)
        cut = r.choice([int(0.012 * SR), int(0.03 * SR), len(hit)])
        feed(eng, cb, np.concatenate([silence(r.choice([0.02, 0.08, 0.3])), hit[:cut]]))
        actions[r.randrange(len(actions))]()
    eng.set_triggers_enabled(True)
    feed(eng, cb, silence(0.3))
    eng.stop()
    check_paired(port.messages, "fuzz")
    assert midi.held == frozenset()
    assert eng.snapshot().error == ""


# =========================================================================== 6. robustness

def test_sung_melody_hum_and_noise_fire_almost_nothing(install_sd, engines):
    eng, port, midi, cb, ids = start_engine_with_bank(install_sd, engines, pitch=True)
    rng = np.random.default_rng(41)
    counts = {}

    def fired_during(x, label):
        n0, r0 = len(ons_of(port, 9)), eng.snapshot().trigger_rejected
        feed(eng, cb, np.concatenate([x, silence(0.4)]))
        time.sleep(1.1)  # the engine publishes the rejected counter once a second
        counts[label] = (len(ons_of(port, 9)) - n0, eng.snapshot().trigger_rejected - r0)
        return counts[label][0]

    notes = [57, 60, 64, 67, 64, 60]
    fired_during(np.concatenate([silence(0.2), sing(notes, legato=False, vibrato_cents=30)]), "sung staccato")
    fired_during(np.concatenate([silence(0.2), sing(notes, legato=True, vibrato_cents=40)]), "sung legato")
    fired_during(np.concatenate([silence(0.2), sing([62, 65, 69, 72], legato=False, seed=3, seconds_each=0.5)]), "sung 2")
    hums = np.concatenate([np.concatenate([percussion("hum", rng), silence(0.3)]) for _ in range(6)])
    fired_during(np.concatenate([silence(0.2), hums]), "6 hums")
    fired_during(silence(4.0, noise_db=-65, seed=9), "noise -65 dB")
    fired_during(silence(4.0, noise_db=-58, seed=10), "noise -58 dB")
    for k, (f, rj) in counts.items():
        say(f"rejection test {k:>16}: fired {f}, rejected {rj}")
    assert counts["sung staccato"][0] <= 2
    assert counts["sung legato"][0] <= 2
    assert counts["sung 2"][0] <= 2
    assert counts["6 hums"][0] <= 2, "hums fired drums"
    assert counts["noise -65 dB"] == (0, 0) and counts["noise -58 dB"] == (0, 0)
    # melody channel still got the sung notes, drums stayed on 9
    mel = [n for c, n, _ in ons_of(port, 0)]
    say(f"melody channel note-ons during rejection tests: {len(mel)}")
    assert len(mel) >= 8
    eng.stop()
    check_paired(port.messages)


def _roll(kind, n, spacing_ms, rng, amp=0.5):
    """n hits whose ONSETS are spaced spacing_ms apart (overlapping tails are summed)."""
    pos = [0]
    for _ in range(n - 1):
        pos.append(pos[-1] + int(rng.uniform(*spacing_ms) * SR / 1000))
    hit_list = [percussion(kind, rng, amp=amp) for _ in range(n)]
    total = pos[-1] + max(len(h) for h in hit_list) + int(0.3 * SR)
    x = np.zeros(total, dtype=np.float32)
    for p, h in zip(pos, hit_list):
        x[p:p + len(h)] += h
    return x, pos


def test_fast_rolls_how_many_hits_are_detected(install_sd, engines):
    eng, port, midi, cb, ids = start_engine_with_bank(install_sd, engines)
    rng = np.random.default_rng(51)
    rows = []

    # (a) the literal request: hits() with 40-60 ms of silence after each hit
    x, truth = hits(list(rng.choice(KINDS3, 40)), rng, gap_s=(0.04, 0.06))
    n0 = len(ons_of(port))
    feed(eng, cb, np.concatenate([silence(0.3), x, silence(0.3)]))
    got_a = len(ons_of(port)) - n0
    onset_spacing = np.diff([t for t, _ in truth]) / SR * 1000
    say(f"hits() gap 40-60 ms (actual onset spacing {onset_spacing.min():.0f}-{onset_spacing.max():.0f} ms, "
        f"median {np.median(onset_spacing):.0f}): played {len(truth)}, trigger note-ons {got_a}")
    rows.append(("hits gap 40-60ms", len(truth), got_a))

    # (b) true onset spacings with hi-hat rolls and snare rolls
    for kind in ("hihat", "snare"):
        for sp in ((40, 60), (60, 80), (80, 100), (100, 140)):
            x, pos = _roll(kind, 24, sp, rng)
            n0 = len(ons_of(port))
            feed(eng, cb, np.concatenate([silence(0.3), x]))
            got = ons_of(port)[n0:]
            right = sum(1 for _, n, _ in got if n == NOTE3[kind])
            say(f"roll {kind:>5} onset spacing {sp[0]:>3}-{sp[1]:<3} ms: played 24, note-ons {len(got)}, "
                f"correct note {right}")
            rows.append((f"{kind} {sp}", 24, len(got)))
    # sanity: a roll slow enough (>= 100 ms between onsets) must be almost fully detected
    for name, played, got in rows:
        if name.endswith("(100, 140)"):
            assert got >= 0.9 * played, (name, played, got)
    eng.stop()
    check_paired(port.messages, "rolls")
    assert midi.held == frozenset()


# =========================================================================== 7. persistence

def _classes_of(bank, clips):
    out = []
    for c in clips:
        t, rel = bank.classify(c)
        out.append((t.id if t else None, rel))
    return out


def _fresh_clips(rng, kinds, n, sr=SR, pre=32):
    clips, truth = [], []
    for _ in range(n):
        k = str(rng.choice(kinds))
        h = percussion(k, rng, sr)
        clips.append(np.concatenate([np.zeros(pre, np.float32), h, np.zeros(sr // 20, np.float32)]))
        truth.append(k)
    return clips, truth


def test_save_load_roundtrip_through_engines_is_identical(install_sd, engines, tmp_path):
    eng, port, midi, cb, ids = start_engine_with_bank(install_sd, engines)
    eng.set_trigger(ids["kick"], name="Big Kick", note=35, velocity_mode="fixed")
    eng.set_trigger_window_ms(10)
    path = str(tmp_path / "triggers.json")
    assert eng.save_triggers(path) == path
    assert not (tmp_path / "triggers.json.tmp").exists(), "temp file left behind"

    eng2 = Engine(EngineConfig(), MidiOut(RecordingPort()))
    assert eng2.load_triggers(str(tmp_path / "nope.json")) is False  # missing file is not an error
    assert eng2.load_triggers(path) is True
    assert eng2.snapshot().triggers == eng.snapshot().triggers
    assert eng2.snapshot().trigger_window_ms == 10.0
    assert eng2.snapshot().trigger_warnings == eng.snapshot().trigger_warnings
    assert [(t.id, t.name, t.note, t.velocity_mode, len(t.clips)) for t in eng2.trigger_bank.triggers] == \
           [(t.id, t.name, t.note, t.velocity_mode, len(t.clips)) for t in eng.trigger_bank.triggers]
    assert next(t for t in eng2.snapshot().triggers if t.id == ids["kick"]).name == "Big Kick"
    # peaks (velocity scaling) survive
    for a, b in zip(eng.trigger_bank.triggers, eng2.trigger_bank.triggers):
        assert np.allclose(a.peaks_db, b.peaks_db)

    clips, truth = _fresh_clips(np.random.default_rng(61), KINDS3, 30)
    a = _classes_of(eng.trigger_bank, clips)
    b = _classes_of(eng2.trigger_bank, clips)
    assert [x[0] for x in a] == [x[0] for x in b], "classification differs after save/load"
    assert np.allclose([x[1] for x in a], [x[1] for x in b], rtol=0.05, atol=0.05), \
        "relative distances differ by more than float16 quantisation should allow"
    name = {t.id: t.name for t in eng.trigger_bank.triggers}
    ok = sum(1 for (tid, _), k in zip(b, truth) if tid is not None and name[tid].lower().endswith(k) or
             (tid is not None and k == "kick" and name[tid] == "Big Kick"))
    say(f"30 fresh hits classified on reloaded bank: {ok}/30 correct; identical to original bank: "
        f"{sum(1 for x, y in zip(a, b) if x[0] == y[0])}/30")
    assert ok >= 28

    # and the reloaded engine really fires, with the saved settings
    cb2 = started(eng2, install_sd())
    eng2.set_pitch_enabled(False)
    obs = play(eng2, cb2, eng2.midi._port, ["kick", "snare", "hihat"] * 5, np.random.default_rng(62))
    notes = [o[0][1] if o else None for o in obs]
    say(f"reloaded engine fires: {notes}")
    assert notes.count(35) >= 4 and notes.count(38) >= 4 and notes.count(42) >= 4
    assert all(o[0][2] == 127 for o in obs[::3] if o), "fixed velocity not restored"
    eng2.stop()
    eng.stop()


def test_save_never_clobbers_with_partial_file_and_default_path_is_not_used(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    eng = Engine(EngineConfig(), MidiOut(RecordingPort()))
    eng.add_trigger("a")
    p = eng.save_triggers()  # default path, redirected to tmp by the env var
    assert p.startswith(str(tmp_path)) and p.endswith("triggers.json")
    assert json.load(open(p, encoding="utf-8"))["triggers"][0]["name"] == "a"


CORRUPT_CASES = {
    "garbage": "{not json at all",
    "empty file": "",
    "truncated": None,  # filled in below: half of a valid file
    "wrong schema": json.dumps({"schema": 99, "triggers": []}),
    "list instead of object": json.dumps([1, 2, 3]),
    "missing note key": json.dumps({"schema": 1, "sample_rate": 48000, "window_ms": 20.0,
                                    "triggers": [{"id": 1, "name": "x"}]}),
    "bad base64": json.dumps({"schema": 1, "sample_rate": 48000, "window_ms": 20.0,
                              "triggers": [{"id": 1, "name": "x", "note": 36, "clips": ["!!!not base64!!!"]}]}),
    "odd byte count": json.dumps({"schema": 1, "sample_rate": 48000, "window_ms": 20.0,
                                  "triggers": [{"id": 1, "name": "x", "note": 36, "clips": ["AAAA"]}]}),
    "bad sample_rate": json.dumps({"schema": 1, "sample_rate": "fast", "window_ms": 20.0, "triggers": []}),
}


@pytest.mark.parametrize("case", list(CORRUPT_CASES))
def test_corrupt_trigger_file_does_not_destroy_the_bank(case, tmp_path):
    eng = Engine(EngineConfig(), MidiOut(RecordingPort()))
    eng.trigger_bank.load_dict(json.loads(trained_dict(KINDS3, 1)))
    eng._refresh_triggers()
    before_infos = eng.snapshot().triggers
    before_win = eng.trigger_bank.window_ms
    before_clips = [[c.copy() for c in t.clips] for t in eng.trigger_bank.triggers]
    text = CORRUPT_CASES[case]
    if text is None:
        text = trained_dict(KINDS3, 1)
        text = text[: len(text) // 2]
    p = tmp_path / "bad.json"
    p.write_text(text, encoding="utf-8")
    outcome = "returned " + repr(None)
    try:
        r = eng.load_triggers(str(p))
        outcome = f"returned {r!r}"
    except Exception as exc:  # noqa: BLE001
        outcome = f"raised {type(exc).__name__}"
        r = exc
    say(f"corrupt file [{case}]: load_triggers {outcome}")
    assert isinstance(r, Exception) or r is False, f"{case}: load_triggers claimed success: {r!r}"
    assert eng.snapshot().triggers == before_infos, f"{case}: trigger list changed"
    assert len(eng.trigger_bank.triggers) == 3
    for t, cl in zip(eng.trigger_bank.triggers, before_clips):
        assert len(t.clips) == len(cl) == 12 and all(np.array_equal(a, b) for a, b in zip(t.clips, cl))
    assert eng.trigger_bank.window_ms == before_win, \
        f"{case}: window_ms changed {before_win} -> {eng.trigger_bank.window_ms} by a failed load"
    assert eng.trigger_bank.model.ready
    t, _ = eng.trigger_bank.classify(np.concatenate([np.zeros(32, np.float32), percussion("snare", np.random.default_rng(1))]))
    assert t is not None and t.name == "snare"


def test_odd_but_parseable_files_load_without_crashing_the_engine(install_sd, engines, tmp_path):
    """A file with a 2-sample clip and an unknown velocity_mode loads; classification and firing must not raise."""
    doc = {"schema": 1, "sample_rate": 48000, "window_ms": 8.0, "triggers": [
        {"id": 1, "name": "tiny", "note": 40, "velocity_mode": "loud", "clips": ["AAAAAA=="], "peaks_db": [-10.0]},
        {"id": 2, "name": "empty", "note": 41, "clips": [], "peaks_db": []}]}
    p = tmp_path / "odd.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    eng, port, midi, cb, fake = new_engine(install_sd, engines)
    try:
        r = eng.load_triggers(str(p))
    except Exception as exc:  # noqa: BLE001
        say(f"odd-but-parseable file: load raised {type(exc).__name__}: {exc}")
        return
    say(f"odd-but-parseable file: load returned {r}, infos {eng.snapshot().triggers}")
    play(eng, cb, port, ["snare", "kick", "hihat"], np.random.default_rng(3))
    eng.stop()
    assert eng.snapshot().error == ""
    check_paired(port.messages)


def test_load_does_not_leave_training_state_inconsistent(tmp_path):
    eng = Engine(EngineConfig(), MidiOut(RecordingPort()))
    eng.trigger_bank.load_dict(json.loads(trained_dict(KINDS3, 1)))
    tid = eng.trigger_bank.triggers[0].id
    p = str(tmp_path / "t.json")
    eng.save_triggers(p)
    eng.start_training(tid)  # wipes that trigger's takes and starts recording
    eng.load_triggers(p)
    st = eng.snapshot()
    assert st.training_id is None and st.training_takes == 0
    assert all(t.takes == 12 for t in st.triggers)


def test_file_saved_at_44100_loads_into_a_48000_bank_and_still_classifies(install_sd, engines, tmp_path):
    sr = 44100
    an, bank44, proc, ids = build_an(sr, KINDS3, NOTE3, seed=3)
    assert bank44.sr == sr and all(len(t.clips) == 12 for t in bank44.triggers)
    # sanity: classifies fine at its own rate
    rng = np.random.default_rng(71)
    x, truth = hits(list(rng.choice(KINDS3, 60)), rng, sr=sr)
    ev = run_an(an, x)
    ok44 = sum(1 for t, k in truth
               if any(e[0] == TRIG_ON and e[1] == NOTE3[k] and t <= i <= t + 0.05 * sr for i, e in ev))
    say(f"44.1 kHz bank at 44.1 kHz: {ok44}/60")
    assert ok44 / 60 >= 0.95
    path = str(tmp_path / "t44.json")
    bank44.save(path)
    assert json.load(open(path))["sample_rate"] == 44100

    eng, port, midi, cb, fake = new_engine(install_sd, engines)
    assert eng.trigger_bank.sr == 48000
    assert eng.load_triggers(path) is True
    b = eng.trigger_bank
    assert b.sr == 48000 and len(b.triggers) == 3
    exp = b.clip_samples
    lens = {c.shape[0] for t in b.triggers for c in t.clips}
    say(f"44.1k->48k clip lengths {lens} (bank clip_samples {exp})")
    assert all(abs(n - exp) <= 4 for n in lens), "resampled clips have the wrong length"
    # pure bank-level classification of 48 kHz clips
    clips, truth = _fresh_clips(np.random.default_rng(72), KINDS3, 60)
    got = [b.classify(c)[0] for c in clips]
    nm = {t.id: t.name for t in b.triggers}
    per = {k: [0, 0] for k in KINDS3}
    for t, k in zip(got, truth):
        per[k][1] += 1
        per[k][0] += bool(t is not None and nm[t.id] == k)
    ok = sum(v[0] for v in per.values())
    say(f"44.1k-trained bank, 48k clips (bank.classify): {ok}/60, per class {per}")
    # end to end through the 48k engine
    feed(eng, cb, silence(0.3))
    pattern = list(np.random.default_rng(73).choice(KINDS3, 60))
    obs = play(eng, cb, port, pattern, np.random.default_rng(74))
    c, w, m, e = accuracy_report(pattern, obs, NOTE3)
    perl = {k: [sum(1 for p, o in zip(pattern, obs) if p == k and o and o[0][1] == NOTE3[k]),
                sum(1 for p in pattern if p == k)] for k in KINDS3}
    say(f"44.1k-trained bank in the 48k engine, live: {c}/60 correct ({w} wrong, {m} missed, {e} extra), per class {perl}")
    assert c / 60 >= 0.95, f"live: {c}/60 correct, {w} wrong, {m} missed (rejected), {e} extra; per class {perl}"
    assert ok / 60 >= 0.95, f"bank.classify: {ok}/60; per class {per}"
    eng.stop()
    check_paired(port.messages)


def test_bank_trained_at_48k_follows_a_stream_that_opens_at_44100(install_sd, engines):
    fake = install_sd(fail=lambda kw: kw["samplerate"] == 48000)  # device only does 44.1 k
    port = RecordingPort()
    eng = Engine(EngineConfig(), MidiOut(port, "rec"))
    try:
        eng.trigger_bank.load_dict(json.loads(trained_dict(KINDS3, 1)))
        eng.start()
        assert eng.snapshot().samplerate == 44100 and eng.trigger_bank.sr == 44100
        cb = fake.stream.callback
        eng.set_pitch_enabled(False)
        feed(eng, cb, silence(0.3, sr=44100))
        pattern = list(np.random.default_rng(81).choice(KINDS3, 45))
        obs = play(eng, cb, port, pattern, np.random.default_rng(82), sr=44100)
        c, w, m, e = accuracy_report(pattern, obs, NOTE3)
        say(f"bank trained at 48k, stream at 44.1k: {c}/45 correct ({w} wrong, {m} missed, {e} extra)")
        assert c / 45 >= 0.9, (c, w, m, e)
        assert all(len(t.clips) == 12 for t in eng.trigger_bank.triggers)
    finally:
        eng.stop()
    check_paired(port.messages)


# =========================================================================== 8. thread safety

def test_hammering_the_bank_while_audio_runs_does_not_break_the_engine(install_sd, engines):
    eng, port, midi, cb, ids = start_engine_with_bank(install_sd, engines)
    rng = np.random.default_rng(91)
    x, truth = hits(list(rng.choice(KINDS3, 90)), rng, gap_s=(0.05, 0.12))
    x = np.concatenate([silence(0.2), x])
    feeder = RealtimeFeeder(cb, x)
    errors: list[BaseException] = []
    seqs: list[int] = []
    stop_poll = threading.Event()
    ops = {"add": 0, "remove": 0, "update": 0, "window": 0, "clear": 0, "train": 0}
    pending = len(truth)

    def poll():  # a GUI-like reader
        while not stop_poll.is_set():
            lh = eng.snapshot().last_hit
            if lh:
                seqs.append(lh[2])
            time.sleep(0.001)

    base = set(ids.values())

    def hammer():
        # The three trained triggers may be renamed / re-noted / re-moded, and the window and enable flag
        # may change, but they are never removed or cleared (so hits keep being classified);
        # extra triggers are added, trained, cleared and removed at will.
        r = random.Random(5)
        try:
            for i in range(300):
                op = r.randrange(9)
                tl = eng.snapshot().triggers
                extras = [t.id for t in tl if t.id not in base]
                if op == 0:
                    if eng.add_trigger() is not None:
                        ops["add"] += 1
                elif op == 1 and extras:
                    eng.remove_trigger(r.choice(extras))
                    ops["remove"] += 1
                elif op == 2:
                    eng.set_trigger(r.choice(list(base) + extras), name=f"n{i}", note=r.randrange(128),
                                    velocity_mode=r.choice(["fixed", "dynamic"]))
                    ops["update"] += 1
                elif op == 3:
                    eng.set_trigger_window_ms(r.choice([4, 6, 8, 12, 20]))
                    ops["window"] += 1
                elif op == 4 and extras:
                    eng.clear_trigger(r.choice(extras))
                    ops["clear"] += 1
                elif op == 5 and extras:
                    eng.start_training(r.choice(extras))
                    ops["train"] += 1
                elif op == 6:
                    eng.stop_training()
                elif op == 7:
                    eng.set_trigger_channel(r.choice([9, 9, 9, 10]))
                elif op == 8:
                    eng.set_triggers_enabled(r.random() < 0.9)
                time.sleep(r.choice([0, 0.002, 0.005, 0.01]))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    poller = threading.Thread(target=poll, daemon=True)
    ham = threading.Thread(target=hammer, daemon=True)
    t0 = time.perf_counter()
    poller.start()
    feeder.start()
    ham.start()
    ham.join(120)
    assert not ham.is_alive(), "hammer thread deadlocked"
    assert feeder.done.wait(len(x) / SR + 20), "audio feeder never finished (analysis stalled/deadlocked?)"
    elapsed = time.perf_counter() - t0
    stop_poll.set()
    poller.join(2)
    time.sleep(1.2)  # let the engine publish its per-second counters
    st = eng.snapshot()
    say(f"hammer: ops {ops}, {elapsed:.1f} s, engine error {st.error!r}, overruns {st.overruns}, "
        f"hop avg {st.hop_us_avg:.0f} us max {st.hop_us_max:.0f} us, hits {st.trigger_hits}")
    regress = sum(1 for a, b in zip(seqs, seqs[1:]) if b < a)
    say(f"last_hit sequence went backwards {regress} times in {len(seqs)} polls (lost update on EngineState)")
    assert errors == [], errors
    assert st.error == "", st.error
    assert eng.running and eng._thread.is_alive(), "analysis thread died"
    assert st.trigger_hits + st.trigger_rejected + sum(t.takes for t in st.triggers) > 20,         "the classification path was not exercised while the bank was being edited"
    eng.set_triggers_enabled(True)
    eng.stop()
    check_paired(port.messages, "hammer")
    assert midi.held == frozenset()


def test_unlocked_read_in_velocity_survives_concurrent_clear():
    """processor.velocity() reads trig.peaks_db outside the bank lock while the UI can clear() it."""
    bank = TriggerBank(SR)
    proc = TriggerProcessor(bank, SR)
    tid = bank.add("a")
    trig = bank.get(tid)
    stop = threading.Event()
    errs: list[BaseException] = []

    def flipper():
        while not stop.is_set():
            trig.peaks_db[:] = [-20.0, -10.0, -5.0]
            trig.peaks_db.clear()

    th = threading.Thread(target=flipper, daemon=True)
    th.start()
    t_end = time.perf_counter() + 1.5
    n = 0
    try:
        while time.perf_counter() < t_end:
            proc.velocity(trig, -12.0)
            n += 1
    except BaseException as exc:  # noqa: BLE001
        errs.append(exc)
    stop.set()
    th.join(2)
    say(f"velocity() vs concurrent peaks_db clear: {n} calls, errors: {errs!r}")
    assert errs == [], (
        "TriggerProcessor.velocity (processor.py:72-73) does len() then min()/max() on trig.peaks_db with no "
        f"lock; a concurrent Trigger clear raised {errs[0]!r} - on the analysis thread that kills the engine")


# =========================================================================== 9. CPU / perf

def _pct(a, p):
    return float(np.percentile(a, p))


def test_processor_cost_per_hop_silence_and_dense_hits():
    _, bank, _, _ = build_an(SR, KINDS3, NOTE3, seed=1)
    budget_us = HOP_MS * 1000.0
    out = {}

    def measure(x, label):
        proc = TriggerProcessor(bank, SR)
        ts, cls_ts = [], []
        for i in range(0, len(x) - HOP + 1, HOP):
            h0 = proc.hits + proc.rejected
            t0 = time.perf_counter_ns()
            proc.process(x[i:i + HOP])
            dt = (time.perf_counter_ns() - t0) / 1000.0
            ts.append(dt)
            if proc.hits + proc.rejected != h0:
                cls_ts.append(dt)
        ts = np.array(ts)
        out[label] = ts
        say(f"{label:>22}: {len(ts)} hops, median {np.median(ts):6.1f} us, p99 {_pct(ts, 99):7.1f} us, "
            f"max {ts.max():8.1f} us (hop budget {budget_us:.0f} us)"
            + (f"; hops that classified ({len(cls_ts)}): median {np.median(cls_ts):.0f} us max {max(cls_ts):.0f} us" if cls_ts else ""))
        return ts, cls_ts

    sil, _ = measure(silence(8.0, noise_db=-80), "silence")
    rng = np.random.default_rng(101)
    x, _ = hits(list(rng.choice(KINDS3, 120)), rng, gap_s=(0.03, 0.08))
    dense, cls = measure(x, "dense hits")
    assert cls, "no classification happened in the dense run"
    assert np.median(sil) < 0.25 * budget_us
    assert _pct(dense, 99) < budget_us
    assert np.median(cls) < budget_us, "classifying one hop costs more than a hop of real time"


def test_bank_edit_and_training_costs_on_a_full_bank():
    """What the UI thread (edits) and the analysis thread (add_take while training) pay for a refit."""
    rng = np.random.default_rng(111)
    bank = TriggerBank(SR)
    kinds = ["kick", "snare", "hihat", "clap", "click", "kick", "snare", "hihat"]
    for k in kinds:
        tid = bank.add(k)
        bank.start_training(tid)
        for _ in range(MAX_TAKES):
            h = percussion(k, rng)
            bank.add_take(np.concatenate([np.zeros(32, np.float32), h[: bank.clip_samples - 32]]), -10.0)
    assert len(bank.triggers) == 8 and all(len(t.clips) == 12 for t in bank.triggers)
    t0 = time.perf_counter()
    for _ in range(5):
        bank.set_window_ms(8.0 + (_ % 2))
    refit_ms = (time.perf_counter() - t0) / 5 * 1000
    t0 = time.perf_counter()
    for _ in range(100):
        bank.classify(np.concatenate([np.zeros(32, np.float32), percussion("snare", rng)])[: bank.clip_samples])
    cls_us = (time.perf_counter() - t0) / 100 * 1e6
    # add_take while 7 other triggers are trained
    tid = bank.triggers[0].id
    bank.start_training(tid)
    takes = []
    for _ in range(MAX_TAKES):
        h = percussion("kick", rng)
        t0 = time.perf_counter()
        bank.add_take(np.concatenate([np.zeros(32, np.float32), h[: bank.clip_samples - 32]]), -10.0)
        takes.append((time.perf_counter() - t0) * 1000)
    say(f"full bank (8x12): full refit {refit_ms:.1f} ms; classify (incl. feature extraction) {cls_us:.0f} us; "
        f"add_take during training median {np.median(takes):.1f} ms max {max(takes):.1f} ms "
        f"(a hop is {HOP_MS:.2f} ms; add_take runs on the analysis thread)")
    assert refit_ms < 500
