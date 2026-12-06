"""Entry point of the standalone `autopipe` executable (PyInstaller)."""

import multiprocessing
import sys

from autopipe.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
