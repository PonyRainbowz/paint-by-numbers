"""Entry point of Patchwork: python -m pbn [image-or-project]"""
from __future__ import annotations

import os
import sys

# Variables that snap-packaged apps (e.g. the VS Code snap's terminal) point at
# their own bundled GTK/GLib files. Qt's GTK theme integration then loads
# mismatched GSettings schemas and aborts with a GLib-GIO-ERROR.
_SNAP_VARS = ("GTK_PATH", "GTK_EXE_PREFIX", "GTK_IM_MODULE_FILE", "GSETTINGS_SCHEMA_DIR",
              "GIO_MODULE_DIR", "LOCPATH")


def _clean_snap_environment() -> None:
    for name in _SNAP_VARS:
        if "/snap/" in os.environ.get(name, ""):
            del os.environ[name]
    for name in ("XDG_DATA_DIRS", "XDG_CONFIG_DIRS"):
        orig = os.environ.get(f"{name}_VSCODE_SNAP_ORIG")
        if orig is not None:
            os.environ[name] = orig
        elif name in os.environ:
            parts = [p for p in os.environ[name].split(":") if "/snap/" not in p or "snapd" in p]
            os.environ[name] = ":".join(parts)


def _carry_over_settings() -> None:
    """Copy the preferences saved under the app's old name, once."""
    from PySide6.QtCore import QSettings

    new = QSettings()
    if new.allKeys():
        return
    old = QSettings("PaintByNumbers", "PaintByNumbers")
    for key in old.allKeys():
        new.setValue(key, old.value(key))


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--selftest":
        from .selftest import run

        return run(sys.argv[2])
    _clean_snap_environment()

    from PySide6.QtWidgets import QApplication

    from .gui.main_window import MainWindow, is_project
    from .gui.widgets import NoWheelOnInputs

    app = QApplication(sys.argv)
    app.setOrganizationName("Patchwork")
    app.setApplicationName("Patchwork")
    _carry_over_settings()
    wheel_filter = NoWheelOnInputs(app)
    app.installEventFilter(wheel_filter)
    win = MainWindow()
    win.show()
    if len(sys.argv) > 1:
        path = sys.argv[1]
        if is_project(path):
            win.load_project_file(path)
        else:
            win.load_image(path)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
