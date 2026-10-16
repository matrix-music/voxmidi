"""PyInstaller entry script (VoxMIDI.exe). Everything lives in voxmidi.app; this file only starts it."""
import sys

from voxmidi.app import main

if __name__ == "__main__":
    sys.exit(main())
