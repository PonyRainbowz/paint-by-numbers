"""Entry script for the PyInstaller build (PyInstaller needs a script, not `-m pbn`)."""
import sys

from pbn.__main__ import main

sys.exit(main())
