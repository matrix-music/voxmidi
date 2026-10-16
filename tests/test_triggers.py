"""Triggers: onset detection, training, classification, velocity, no stuck notes."""

import numpy as np
import pytest

from voxmidi.audio.analyzer import Analyzer
from voxmidi.triggers.bank import MAX_TAKES, TriggerBank
from voxmidi.triggers.onset import OnsetDetector
from voxmidi.triggers.processor import TAKE, TRAIN_DONE, TRIG_OFF, TRIG_ON, TriggerProcessor

from .synth import SR, hits, percussion, silence, sing

NOTES = {"kick": 36, "snare": 38, "hihat": 42}


def detect(x, **kw):
    od = OnsetDetector(SR, **kw)
    out = []
    for i in range(0, len(x) - 127, 128):
        out += od.process(x[i:i + 128], i)
    return out


def feed(an, x):
    """Run audio through the analyzer; returns [(sample at end of hop, event), ...] for trigger events."""
    out = []
    for i in range(0, len(x) - 127, 128):
        for e in an.process(x[i:i + 128]):
            if e[0] in (TRIG_ON, TRIG_OFF, TAKE, TRAIN_DONE):
                out.append((i + 128, e))
    return out


def trained_analyzer(kinds=("kick", "snare", "hihat"), seed=1, window_ms=8.0):
    bank = TriggerBank(SR, window_ms=window_ms)
    proc = TriggerProcessor(bank, SR)
    an = Analyzer(SR, triggers=proc)
    an.set_pitch_enabled(False)  # triggers only
    rng = np.random.default_rng(seed)
    for k in kinds:
        tid = bank.add(k, NOTES.get(k))
        bank.start_training(tid)
        x, _ = hits([k] * MAX_TAKES, rng)
        ev = feed(an, x)
        assert bank.get(tid) is not None and len(bank.get(tid).clips) == MAX_TAKES, (k, ev)
        assert bank.training_id is None
    return an, bank, proc


# ------------------------------------------------------------------ onsets

def test_onsets_are_found_within_a_millisecond_with_no_extras():
    rng = np.random.default_rng(3)
    kinds = list(rng.choice(["kick", "snare", "hihat", "clap", "click"], 80))
    x, truth = hits(kinds, rng, gap_s=(0.06, 0.4))  # includes 60 ms rolls
    ons = np.array(detect(x))
    tp = np.array([t for t, _ in truth])
    err = np.array([np.min(np.abs(ons - t)) for t in tp]) / SR * 1000
    assert np.all(err < 1.5), err.max()
    extra = sum(1 for o in ons if np.min(np.abs(tp - o)) > 0.01 * SR)
    assert extra == 0 and len(ons) == len(tp)


def test_quiet_noise_has_no_onsets():
    assert detect(silence(3.0, noise_db=-65)) == []


def test_singing_produces_few_onsets():
    x = np.concatenate([silence(0.2), sing([57, 59, 60, 62, 64], legato=True, vibrato_cents=40)])
    assert len(detect(x)) <= 2


# ------------------------------------------------------------------ training

def test_training_records_twelve_takes_then_stops():
    bank = TriggerBank(SR)
    an = Analyzer(SR, triggers=TriggerProcessor(bank, SR))
    tid = bank.add("kick")
    bank.start_training(tid)
    x, _ = hits(["kick"] * 15, np.random.default_rng(0))
    ev = [e for _, e in feed(an, x)]
    takes = [e for e in ev if e[0] == TAKE]
    assert [e[2] for e in takes] == list(range(1, 13))
    assert (TRAIN_DONE, tid, 12) in ev and bank.training_id is None
    assert not any(e[0] == TRIG_ON for e in ev[: ev.index((TRAIN_DONE, tid, 12)) + 1])


def test_too_quiet_takes_are_ignored():
    bank = TriggerBank(SR)
    an = Analyzer(SR, triggers=TriggerProcessor(bank, SR))
    an.tracker.p.gate_db = -80
    an.triggers.set_gate_db(-80)
    tid = bank.add("kick")
    bank.start_training(tid)
    rng = np.random.default_rng(0)
    x = np.concatenate([silence(0.2)] + [np.concatenate([percussion("kick", rng, amp=0.003), silence(0.3)])
                                         for _ in range(5)])
    feed(an, x)
    assert len(bank.get(tid).clips) == 0


def test_default_notes_follow_the_spec():
    bank = TriggerBank(SR)
    notes = [bank.get(bank.add()).note for _ in range(4)]
    assert notes == [36, 38, 42, 46]
    for _ in range(4):
        bank.add()
    assert bank.add() is None  # 8 is the maximum


# ------------------------------------------------------------------ classification

@pytest.mark.parametrize("window_ms", [6.0, 8.0, 12.0])
def test_three_well_separated_triggers_are_95_percent_correct(window_ms):
    """Spec acceptance: 3 well-separated triggers >= 95% after training."""
    an, bank, proc = trained_analyzer(window_ms=window_ms)
    rng = np.random.default_rng(42)
    kinds = list(rng.choice(["kick", "snare", "hihat"], 150))
    x, truth = hits(kinds, rng)
    ev = feed(an, x)
    ons = [(i, e[1]) for i, e in ev if e[0] == TRIG_ON]
    correct = 0
    for t, k in truth:
        got = [n for i, n in ons if t <= i <= t + int(0.05 * SR)]
        correct += bool(got) and got[0] == NOTES[k]
    acc = correct / len(truth)
    print(f"window {window_ms} ms: {acc * 100:.1f}% of {len(truth)} hits correct, {proc.rejected} rejected")
    assert acc >= 0.95


def test_trigger_latency_is_window_plus_at_most_one_hop():
    an, bank, proc = trained_analyzer(window_ms=8.0)
    rng = np.random.default_rng(7)
    x, truth = hits(["snare"] * 20, rng)
    ev = feed(an, x)
    lat = []
    for t, _ in truth:
        on = [i for i, e in ev if e[0] == TRIG_ON and i >= t]
        lat.append((on[0] - t) / SR * 1000)
    print(f"onset -> note-on: median {np.median(lat):.2f} ms, max {max(lat):.2f} ms")
    assert max(lat) <= 8.0 + 128 / SR * 1000 + 1.0


def test_sung_notes_are_mostly_rejected():
    an, bank, proc = trained_analyzer()
    x = np.concatenate([silence(0.2), sing([57, 60, 64, 67, 64, 60], legato=False, vibrato_cents=30)])
    fired = [e for _, e in feed(an, x) if e[0] == TRIG_ON]
    print(f"singing: {len(fired)} triggers fired, {proc.rejected} rejected")
    assert len(fired) <= 2


def test_two_triggers_trained_on_the_same_sound_get_a_confusion_warning():
    bank = TriggerBank(SR)
    an = Analyzer(SR, triggers=TriggerProcessor(bank, SR))
    rng = np.random.default_rng(5)
    for name in ("snare A", "snare B"):
        tid = bank.add(name)
        bank.start_training(tid)
        feed(an, hits(["snare"] * 12, rng)[0])
    assert bank.warnings and bank.warnings[0][2] > 0.15


# ------------------------------------------------------------------ velocity / notes

def test_dynamic_velocity_follows_loudness_and_fixed_is_full():
    an, bank, proc = trained_analyzer()
    rng = np.random.default_rng(9)
    vel = {}
    for amp in (0.12, 0.6):
        x = np.concatenate([silence(0.2), percussion("snare", rng, amp=amp), silence(0.3)])
        vel[amp] = [e[2] for _, e in feed(an, x) if e[0] == TRIG_ON][0]
    assert vel[0.12] < vel[0.6]
    snare = next(t for t in bank.triggers if t.name == "snare")
    bank.update(snare.id, velocity_mode="fixed")
    x = np.concatenate([silence(0.2), percussion("snare", rng, amp=0.12), silence(0.3)])
    assert [e[2] for _, e in feed(an, x) if e[0] == TRIG_ON] == [127]


def test_every_trigger_note_on_gets_a_note_off():
    an, bank, proc = trained_analyzer()
    rng = np.random.default_rng(11)
    x, _ = hits(list(rng.choice(["kick", "snare", "hihat"], 60)), rng, gap_s=(0.04, 0.3))
    ev = [e for _, e in feed(an, x)] + an.release()
    held = {}
    for e in ev:
        if e[0] == TRIG_ON:
            held[e[1]] = held.get(e[1], 0) + 1
        elif e[0] == TRIG_OFF:
            held[e[1]] = held.get(e[1], 0) - 1
    # a fast re-hit of the same note replaces its pending off, so ons >= offs per note,
    # and MidiOut never stacks two note-ons on one key; nothing may stay pending
    assert all(v >= 0 for v in held.values())
    assert proc._offs == []


def test_disabled_triggers_fire_nothing_but_training_still_works():
    an, bank, proc = trained_analyzer()
    proc.enabled = False
    rng = np.random.default_rng(13)
    x, _ = hits(["kick", "snare"] * 5, rng)
    assert not any(e[0] == TRIG_ON for _, e in feed(an, x))
    tid = bank.add("clap")
    bank.start_training(tid)
    feed(an, hits(["clap"] * 12, rng)[0])
    assert len(bank.get(tid).clips) == 12


# ------------------------------------------------------------------ persistence

def test_save_and_load_round_trip(tmp_path):
    an, bank, proc = trained_analyzer()
    path = tmp_path / "triggers.json"
    bank.save(str(path))
    bank2 = TriggerBank(SR)
    bank2.load(str(path))
    assert [(t.name, t.note, len(t.clips)) for t in bank2.triggers] == [(t.name, t.note, len(t.clips)) for t in bank.triggers]
    rng = np.random.default_rng(21)
    for k in ("kick", "snare", "hihat"):
        clip = np.concatenate([np.zeros(32, np.float32), percussion(k, rng)])[: bank.clip_samples]
        a, b = bank.classify(clip)[0], bank2.classify(clip)[0]
        assert a is not None and b is not None and a.name == b.name == k
