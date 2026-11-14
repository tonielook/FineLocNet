"""Launch FineLocNet Workbench with the current Python interpreter."""

import os
import sys
from pathlib import Path


def launch():
    if sys.version_info[:2] != (3, 11):
        raise SystemExit(
            f"FineLocNet Workbench requires Python 3.11; this interpreter is {sys.version.split()[0]}."
        )
    root = str(Path(__file__).resolve().parent)
    existing = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = root + (os.pathsep + existing if existing else "")
    from main_workbench.app import main

    return main()


if __name__ == "__main__":
    raise SystemExit(launch())
