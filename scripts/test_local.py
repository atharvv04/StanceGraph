"""Run the full suite with a new project-local temporary directory on any OS."""

from pathlib import Path
import subprocess
import sys
from uuid import uuid4


def main():
    work = Path(__file__).resolve().parents[1] / "work"
    work.mkdir(exist_ok=True)
    basetemp = work / f"pytest-{uuid4().hex}"
    command = [sys.executable, "-m", "pytest", f"--basetemp={basetemp}", *sys.argv[1:]]
    return subprocess.call(command, cwd=work.parent)


if __name__ == "__main__":
    raise SystemExit(main())
