#!/usr/bin/env bash
# Launch the paint-by-numbers tool with a clean environment. Terminals inside the VS Code snap
# inject the snap's GTK/GLib paths, which crash Qt's GTK theme integration;
# ROS adds packages to PYTHONPATH that don't belong in this venv.
cd "$(dirname "$0")"
unset PYTHONPATH GTK_PATH GTK_EXE_PREFIX GTK_IM_MODULE_FILE GSETTINGS_SCHEMA_DIR GIO_MODULE_DIR LOCPATH
if [ -n "$XDG_DATA_DIRS_VSCODE_SNAP_ORIG" ]; then
    export XDG_DATA_DIRS="$XDG_DATA_DIRS_VSCODE_SNAP_ORIG"
fi
exec .venv/bin/python -m pbn "$@"
