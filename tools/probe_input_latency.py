"""Which input buffer can this microphone really run?

Opens the mic for a few seconds per setting and counts driver glitches. Nothing is
recorded or saved. Close FL Studio / Discord first: WDM-KS cannot open a mic another
program is using, and then VoxMIDI falls back to WASAPI shared (22 ms).

    python tools/probe_input_latency.py "part of the mic name"

Without a name it lists the inputs it could probe.
"""

from __future__ import annotations

import sys
import time

import sounddevice as sd

SECONDS = 4.0


def run(dev: int, api: str, sr: int, block: int, lat) -> str:
    st = {"cb": 0, "bad": 0}

    def cb(indata, frames, t, status):
        st["cb"] += 1
        if status.input_overflow or status.input_underflow:
            st["bad"] += 1

    extra = sd.WasapiSettings(exclusive=True) if api == "Windows WASAPI" else None
    try:
        with sd.InputStream(device=dev, channels=1, samplerate=sr, blocksize=block, dtype="float32",
                            latency=lat, extra_settings=extra, callback=cb) as s:
            time.sleep(SECONDS)
            rep = s.latency
    except Exception as exc:  # noqa: BLE001 - report every failure, keep probing
        return f"cannot open ({str(exc).split('[')[0].strip()})"
    expected = SECONDS * sr / block
    ok = st["bad"] == 0 and st["cb"] >= 0.95 * expected
    return (f"buffer {rep * 1000:5.1f} ms  callbacks {st['cb']}/{expected:.0f}  glitches {st['bad']}"
            f"  -> {'OK' if ok else 'NOT CLEAN'}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1].startswith("-"):
        print(__doc__)
        return
    apis = sd.query_hostapis()
    if len(sys.argv) < 2:
        print(__doc__)
        names = sorted({d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0
                        and apis[d["hostapi"]]["name"] in ("Windows WDM-KS", "Windows WASAPI")})
        print("Inputs:\n" + "\n".join(f"  {n}" for n in names))
        return
    part = sys.argv[1]
    found = False
    for i, d in enumerate(sd.query_devices()):
        api = apis[d["hostapi"]]["name"]
        if part.lower() not in d["name"].lower() or d["max_input_channels"] < 1:
            continue
        if api not in ("Windows WDM-KS", "Windows WASAPI"):
            continue
        found = True
        mode = "exclusive" if api == "Windows WASAPI" else ""
        print(f"\n[{i}] {d['name']}  ({api} {mode})")
        for sr in (48000, 44100):
            for block in (128, 64):
                for lat in ("low", 0.008, 0.005, 0.003):
                    print(f"  {sr} Hz  block {block:3d}  request {lat!s:5}: {run(i, api, sr, block, lat)}")
    if not found:
        print(f"no WDM-KS / WASAPI input matching {part!r}")


if __name__ == "__main__":
    main()
