# PyInstaller spec for Patchwork. Build with:  pyinstaller packaging/patchwork.spec
# (from the repo root, with the app and pyinstaller installed). Output: dist/Patchwork/
from PyInstaller.utils.hooks import collect_data_files

a = Analysis(
    ["launch.py"],
    pathex=[".."],
    datas=collect_data_files("ezdxf"),
    excludes=[
        # Not used by the app; keeps the bundle small.
        "tkinter", "matplotlib", "IPython", "pytest", "sklearn", "skimage", "pandas",
        "PySide6.QtNetwork", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtOpenGL",
        "PySide6.QtSvg", "PySide6.QtDBus",
    ],
    noarchive=False,
)
# OpenCV's video codecs (opencv_videoio_ffmpeg*.dll on Windows) are only loaded for video.
a.binaries = [b for b in a.binaries if "opencv_videoio_ffmpeg" not in b[0]]
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Patchwork",
    console=False,  # a window app: no terminal next to it
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Patchwork", upx=False)
