"""Built-in sounds: a drum kit for triggers and a few synth presets,
so the app is playable and tunable with no DAW open.

INTERFACE CONTRACT - the real-time sound engine (engine.py), the engine and
the UI depend on exactly these names.

presets.py
    @dataclass(frozen=True) SynthPreset:
        name: str
        osc1: str                 # "saw" | "square" | "triangle" | "sine"
        osc2: str | None          # second oscillator (same choices) or None
        osc2_detune_cents: float  # osc2 detune against osc1
        osc2_level: float         # 0..1
        sub_level: float          # 0..1, sine one octave down
        noise_level: float        # 0..1 (breath / air)
        cutoff_hz: float          # low-pass cutoff at rest
        resonance: float          # 0..0.9
        filter_env_octaves: float # filter envelope depth (octaves above cutoff at peak)
        keytrack: float           # 0..1, cutoff follows the note (1 = fully)
        amp_adsr: tuple[float, float, float, float]     # attack s, decay s, sustain 0..1, release s
        filter_adsr: tuple[float, float, float, float]
        lfo_rate_hz: float
        vibrato_cents: float      # LFO -> pitch
        lfo_filter_octaves: float # LFO -> cutoff
        glide_s: float            # portamento between legato notes (mono presets)
        mono: bool                # True: one voice, legato; False: polyphonic
        delay_s: float            # feedback delay time (0 = off)
        delay_feedback: float     # 0..0.85
        delay_mix: float          # 0..1
        gain_db: float            # output trim so presets sit at similar loudness
    PRESETS: dict[str, SynthPreset]   # at least "Lead", "Bass", "Pad"; more welcome ("Pluck", "Keys", "Saw stack"...)
    MELODY_DEFAULT = "Lead"; CHORD_DEFAULT = "Pad"

kit.py
    KIT_SOUNDS: tuple[str, ...]   # sound names, e.g. ("kick", "snare", "clap", "closed_hat", "open_hat",
                                  #  "low_tom", "mid_tom", "high_tom", "rim", "cowbell", "crash", ...)
    GM_DEFAULT: dict[int, str]    # General MIDI drum note -> kit sound (36 kick, 38 snare, 39 clap,
                                  # 42 closed_hat, 46 open_hat, 45 low_tom, 47 mid_tom, 50 high_tom,
                                  # 37 rim, 56 cowbell, 49 crash, ...)
    load_kit(sample_rate: int) -> dict[str, np.ndarray]   # name -> float32 mono, peak <= 0.9,
                                  # resampled to sample_rate; loaded from voxmidi/sounds/kit/*.wav
    generate_kit(out_dir) -> None # (re)synthesises every WAV (48 kHz 16-bit mono) with numpy only -
                                  # the kit is our own synthesis, so it is royalty-free
"""
