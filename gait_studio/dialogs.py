"""Native file dialogs (the desktop's own Open / Save windows), opened by the app's server.

Gait Studio runs on your machine, so the server can show the system dialog: zenity (GTK)
when available, else Tk. They start in `folder` (default: the current folder). Each call
blocks until the dialog closes and returns the chosen path, or None when cancelled.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


class DialogUnavailable(RuntimeError):
    """No desktop to show a dialog on (no display, or neither zenity nor Tk)."""


def _filters(filters: dict[str, str]) -> list[str]:
    """{"Gait": "*.yaml"} -> zenity --file-filter args (plus All files)."""
    return [f"--file-filter={name} | {pat}" for name, pat in filters.items()] + \
        ["--file-filter=All files | *"]


_TK = """
import sys, tkinter as tk
from tkinter import filedialog
mode, title, folder, name, *pats = sys.argv[1:]
root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
types = [(pats[i], pats[i + 1]) for i in range(0, len(pats), 2)] + [("All files", "*")]
if mode == "save":
    p = filedialog.asksaveasfilename(title=title, initialdir=folder, initialfile=name,
                                     filetypes=types)
else:
    p = filedialog.askopenfilename(title=title, initialdir=folder, filetypes=types)
print(p or "", end="")
"""


def _run(mode: str, title: str, folder: Path, name: str, filters: dict[str, str]
         ) -> str | None:
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise DialogUnavailable("no display to show a file dialog on")
    if shutil.which("zenity"):
        cmd = ["zenity", "--file-selection", f"--title={title}",
               f"--filename={folder / name if name else str(folder) + os.sep}",
               *_filters(filters)]
        if mode == "save":
            cmd.append("--save")
        r = subprocess.run(cmd, capture_output=True, text=True)
        return r.stdout.strip() or None  # exit 1 = cancelled
    flat = [x for kv in filters.items() for x in kv]
    try:
        r = subprocess.run([sys.executable, "-c", _TK, mode, title, str(folder), name, *flat],
                           capture_output=True, text=True)
    except OSError as e:
        raise DialogUnavailable(str(e)) from None
    if r.returncode != 0:
        raise DialogUnavailable("no file dialog available (install zenity or Tk)")
    return r.stdout.strip() or None


def open_file(title: str, filters: dict[str, str], folder: str | Path | None = None
              ) -> str | None:
    """Pick an existing file."""
    return _run("open", title, Path(folder or Path.cwd()).resolve(), "", filters)


def save_file(title: str, name: str, filters: dict[str, str],
              folder: str | Path | None = None) -> str | None:
    """Pick where to save (`name` is suggested); the dialog asks before overwriting."""
    return _run("save", title, Path(folder or Path.cwd()).resolve(), name, filters)
