"""Chords: each sung scale degree plays a chord on its own channel.

INTERFACE CONTRACT - the real-time player (player.py), the engine and the UI
depend on exactly these names. Implementation lives in theory.py, mapping.py
and voicing.py.

theory.py
    QUALITIES: dict[str, tuple[int, ...]]  # name -> semitone intervals from the root, e.g.
        "maj" (0,4,7), "min" (0,3,7), "dim" (0,3,6), "aug" (0,4,8), "sus2" (0,2,7), "sus4" (0,5,7),
        "5" (0,7) power chord, "6", "m6", "7" (dominant), "maj7", "m7", "m7b5", "dim7", "mMaj7",
        "add9", "madd9", "9", "maj9", "m9" - at least these.
    @dataclass(frozen=True) Chord(root: int 0-11, quality: str, bass: int | None = None)
        bass = pitch class of a slash-chord bass note (e.g. C/E -> Chord(0, "maj", 4)), None otherwise.
        Chord.pitch_classes() -> tuple[int, ...]   (root first, then the rest; bass included if set)
        Chord.name() -> str   e.g. "C", "Am", "Bdim", "G7", "Fmaj7", "Dsus4", "E5", "C/E"
    parse_chord(text: str) -> Chord   (inverse of name(); raises ValueError)

mapping.py
    PRESETS: tuple[str, ...]   # at least "Triads" (default), "Sevenths", "Sus2", "Sus4", "Power", "Add9"
    class ChordMap:
        __init__(self, preset: str = "Triads")
        preset: str
        overrides: dict[int, Chord | None]   # sung pitch class -> chord (None = no chord for that note)
        chord_for(self, sung_pc: int, root: int, scale: str, custom: tuple | None = None) -> Chord | None
            # the chord for a sung pitch class in the given key (scales.py names incl. "Custom"):
            # override if present, else the preset's chord for that scale degree; notes outside the
            # key -> None (they cannot normally be sung once the key restricts the melody).
            # Non-heptatonic scales (pentatonic, blues, whole tone, chromatic, custom) need a sensible
            # rule - document it (e.g. build from the nearest parent major/minor scale; chromatic ->
            # major triads on every note).
        table(self, root, scale, custom=None) -> list[tuple[int, Chord | None]]  # (pc, chord) per key note
        to_dict() / from_dict(d) -> ChordMap   # JSON-safe
    suggestions_for_note(sung_pc, root, scale, custom=None, n=8) -> list[Chord]
        # chords that contain the sung note and fit the key, best first (diatonic first, then common
        # borrowed chords, slash chords where musical)
    suggest_for_melody(histogram12, root, scale, custom=None) -> dict[int, Chord]
        # "Suggest chords for my melody": a chord per key note weighted by how much each note was
        # sung (pitch-class histogram, 12 floats), favouring a coherent progression (I IV V vi ...)

voicing.py
    @dataclass Voicing(follow: bool = True, shift: int = 0, inversion: int = 0,
                       spread: str = "close", bass: bool = False)
        follow  True: chord sits around the sung note's octave; False: fixed octave from `shift`
        shift   octaves relative to the default fixed position (C3..C4 region) when follow is False,
                and an extra octave offset when follow is True (-2..+2)
        inversion 0 = root position, 1 = first, 2 = second, 3 = third (if the chord has 4+ notes)
        spread  "close" | "open" (drop-2 style) | "wide" (root low, upper notes an octave up)
        bass    True: add the SUNG note an octave or two below the chord as a bassline note
    voice(chord: Chord, sung_midi: int, v: Voicing) -> list[int]   # sorted, unique, all within 21..108
"""
