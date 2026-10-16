"""Live latency + CPU measurement through a loopback cable.

Plays voice-like note bursts into an output device (default: VB-Audio
"CABLE Input"), runs the real Engine (real stream, real threads) on the
matching input ("CABLE Output"), and for each burst reports

  algorithmic  onset sample -> sample at which the note-on decision fell
               (exact, counted in samples on the live stream)
  dispatch     the hop's last sample arrives in Python -> note-on handed to
               the MIDI port (measured: wake-up + processing + send)
  total        driver input latency as the stream reports it + algorithmic
               + dispatch. PortAudio's WASAPI ADC timestamps were tried and
               are unusable (they land after the MIDI send).

Caveat: with VB-Cable's capture side at 192 kHz and playback at 48 kHz the
cable inserts sample discontinuities ~30x/s, which a real microphone does not.
Set CABLE Output to 48 kHz (Sound control panel > Recording > CABLE Output >
Properties > Advanced) for clean results.

Usage:
    python tools/measure_latency.py [--exclusive] [--block 128] [--idle 10] [--reps 3]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root, from any folder

import argparse
import statistics
import threading
import time

import numpy as np

from voxmidi.audio.devices import sd
from voxmidi.audio.engine import Engine, EngineConfig
from voxmidi.dsp.notes import hz_to_midi
from voxmidi.dsp.tracker import NOTE_ON
from voxmidi.midi.output import MidiOut

from tests.synth import silence, voice  # noqa: E402

NOTES_HZ = [155.56, 196.0, 261.63, 349.23, 440.0, 587.33, 880.0, 110.0, 130.81]


class TimedPort:
    def __init__(self):
        self.sent = []  # (perf_counter, msg)

    def send(self, msg):
        self.sent.append((time.perf_counter(), msg))

    def close(self):
        pass


def find(name_part: str, kind: str, api: str = "Windows WASAPI") -> int:
    s = sd()
    apis = s.query_hostapis()
    for i, d in enumerate(s.query_devices()):
        if name_part.lower() in d["name"].lower() and apis[d["hostapi"]]["name"] == api \
                and d[f"max_{kind}_channels"] > 0:
            return i
    raise SystemExit(f"no {api} {kind} device matching {name_part!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="CABLE Input")
    ap.add_argument("--inp", default="CABLE Output")
    ap.add_argument("--exclusive", action="store_true")
    ap.add_argument("--in-api", default="Windows WASAPI",
                    help='host API of the input, e.g. "Windows WDM-KS" (the app default)')
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--idle", type=float, default=10.0, help="seconds of silence for the idle CPU figure")
    args = ap.parse_args()
    s = sd()
    sr = 48000
    out_dev, in_dev = find(args.out, "output"), find(args.inp, "input", args.in_api)

    parts = [silence(0.5, noise_db=-90)]
    for _ in range(args.reps):
        for f in NOTES_HZ:
            parts.append(voice(f, 0.35, amp=0.25))
            parts.append(silence(0.35, noise_db=-90))
    sig = np.concatenate(parts)

    port = TimedPort()
    eng = Engine(EngineConfig(device=in_dev, blocksize=args.block, exclusive=args.exclusive),
                 midi=MidiOut(port, "timed"))

    # Hook 1: raw input with ring-buffer sample indices, ADC and arrival times per block.
    blocks = []  # (first_ring_index, adc_perf, arrival_perf, samples)
    orig_cb = eng._callback

    def hooked(indata, frames, time_info, status):
        arrival = time.perf_counter()
        adc, now_s = time_info.inputBufferAdcTime, time_info.currentTime
        adc_perf = arrival - (now_s - adc) if adc > 0 and now_s > 0 else arrival - frames / sr
        blocks.append((eng._ring.write_count, adc_perf, arrival, indata[:, 0].copy()))
        orig_cb(indata, frames, time_info, status)
    eng._callback = hooked

    eng.start()
    st = eng.snapshot()
    api_label = args.in_api.replace("Windows ", "")
    if args.in_api == "Windows WASAPI":
        api_label += " exclusive" if args.exclusive else " shared"
    print(f"input: {s.query_devices(in_dev)['name']}  {api_label}"
          f"  block {args.block}  sr {st.samplerate}  PortAudio-reported input latency {st.stream_latency_ms:.1f} ms")

    # Hook 2: ring index at which each note event was decided.
    decided = []  # (ring_index_end_of_hop, event)
    an = eng._analyzer
    orig_process = an.process

    def process(buf):
        ev = orig_process(buf)
        for e in ev:
            decided.append((eng._ring.read_count, e))
        return ev
    an.process = process

    time.sleep(args.idle)
    st = eng.snapshot()
    print(f"IDLE   {args.idle:.0f} s of silence: engine work {st.cpu_analysis_pct:.2f}% of one core "
          f"(timed), whole process {st.cpu_process_pct:.2f}% (OS counters)")

    pos = [0]
    done = threading.Event()

    def out_cb(outdata, frames, time_info, status):
        chunk = sig[pos[0]:pos[0] + frames]
        outdata[:] = 0
        outdata[:len(chunk), 0] = chunk
        if outdata.shape[1] > 1:
            outdata[:len(chunk), 1] = chunk
        pos[0] += frames
        if pos[0] >= sig.shape[0]:
            done.set()

    blocks.clear()
    decided.clear()
    port.sent.clear()
    snaps = []
    with s.OutputStream(device=out_dev, channels=2, samplerate=sr, dtype="float32", callback=out_cb,
                        extra_settings=s.WasapiSettings(auto_convert=True)):
        t_end = time.perf_counter() + sig.shape[0] / sr + 2
        while not done.is_set() and time.perf_counter() < t_end:
            time.sleep(1.0)
            snaps.append(eng.snapshot())
        time.sleep(0.6)
    eng.stop()

    # PortAudio's WASAPI ADC timestamps proved unusable (they put the ADC
    # *after* the MIDI send), so the driver's share is the latency the stream
    # reports; algorithmic and dispatch parts are measured.
    driver_ms = st.stream_latency_ms
    first = blocks[0][0]
    starts = np.array([b[0] for b in blocks])
    arrivals = np.array([b[2] for b in blocks])
    x = np.concatenate([b[3] for b in blocks])

    def block_of(idx):
        return int(np.searchsorted(starts, idx, side="right") - 1)

    # Burst onsets: first loud sample after >= 0.2 s of quiet.
    onsets, last = [], -10 ** 9
    for rel in np.flatnonzero(np.abs(x) > 0.01):
        if rel - last > int(0.2 * sr):
            onsets.append(first + rel)
        last = rel

    note_on_sends = [t for t, m in port.sent if m.type == "note_on"]
    on_decisions = [(idx, e) for idx, e in decided if e[0] == NOTE_ON]
    assert len(note_on_sends) == len(on_decisions), "send/decision bookkeeping mismatch"

    expected = [round(hz_to_midi(f)) for f in NOTES_HZ] * args.reps
    rows = []  # (expected, first_note, algo_ms, total_ms, extra_note_ons)
    for n, on in enumerate(onsets[:len(expected)]):
        end = onsets[n + 1] if n + 1 < len(onsets) else on + sr
        hits = [k for k, (idx, _) in enumerate(on_decisions) if on <= idx < end]
        if not hits:
            rows.append((expected[n], None, None, None, 0))
            continue
        k = hits[0]
        idx, (_, note, _) = on_decisions[k]
        algo = (idx - on) / sr * 1000.0
        # Dispatch: the hop's last sample reached Python -> note-on sent.
        dispatch = (note_on_sends[k] - arrivals[block_of(idx - 1)]) * 1000.0
        total = driver_ms + algo + dispatch
        rows.append((expected[n], note, algo, total, len(hits) - 1))

    wrong = sum(1 for e, g, *_ in rows if g is not None and g != e)
    missed = sum(1 for r in rows if r[1] is None)
    flaps = sum(r[4] for r in rows)
    print(f"\nbursts {len(onsets)} (expected {len(expected)}); first note wrong {wrong}, missed {missed}; "
          f"extra note-ons inside bursts {flaps}")
    print(f" note    Hz    algorithmic ms   total ms = driver {driver_ms:.1f} + algo + dispatch (median / max)   extra note-ons")
    for f in NOTES_HZ:
        m = round(hz_to_midi(f))
        r = [row for row in rows if row[0] == m and row[2] is not None]
        if not r:
            print(f"  {m:3d} {f:7.1f}   MISSED")
            continue
        al = [row[2] for row in r]
        to = [row[3] for row in r]
        ex = sum(row[4] for row in r)
        print(f"  {m:3d} {f:7.1f}   {statistics.median(al):6.1f}          {statistics.median(to):6.1f} / {max(to):6.1f}"
              f"          {ex}")
    hi = [row for row in rows if row[2] is not None and row[0] >= round(hz_to_midi(150.0))]
    if hi:
        to = [row[3] for row in hi]
        al = [row[2] for row in hi]
        print(f"\n>= 150 Hz: total median {statistics.median(to):.1f} ms, max {max(to):.1f} ms (target <= 30); "
              f"of which algorithmic median {statistics.median(al):.1f} ms, "
              f"driver {driver_ms:.1f} ms, dispatch median {statistics.median([t - a - driver_ms for t, a in zip(to, al)]):.2f} ms")
    act = snaps[1:-1] or snaps
    print(f"ACTIVE singing: engine work {statistics.mean(c.cpu_analysis_pct for c in act):.2f}% of one core, "
          f"process {statistics.mean(c.cpu_process_pct for c in act):.2f}%; hop max {max(c.hop_us_max for c in act):.0f} us; "
          f"overruns {act[-1].overruns}, xruns {act[-1].xruns}")
    print(f"held notes after stop: {len(eng.midi.held)}")


if __name__ == "__main__":
    main()
