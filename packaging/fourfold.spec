# PyInstaller spec for Fourfold (one-folder build; the installer wraps it).
# Build:  pyinstaller packaging/fourfold.spec --noconfirm   (from the repository root)
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).parent
datas = [(str(ROOT / "fourframes" / "resources"), "fourframes/resources")]
datas += collect_data_files("imageio_ffmpeg")          # bundled ffmpeg executable
binaries = collect_dynamic_libs("pillow_jxl") if __import__("importlib").util.find_spec("pillow_jxl") else []
hidden = ["pillow_jxl"] if binaries else []

# Qt modules the app doesn't use: keeps the install around 250 MB smaller.
excludes = ["tkinter", "matplotlib", "scipy", "pandas", "IPython", "pytest",
            "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
            "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.Qt3DCore", "PySide6.Qt3DRender",
            "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtPdf",
            "PySide6.QtBluetooth", "PySide6.QtNetwork", "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtDesigner",
            "PySide6.QtOpenGL", "PySide6.QtSvg", "PySide6.QtPositioning", "PySide6.QtLocation"]

a = Analysis([str(ROOT / "main.py")], pathex=[str(ROOT)], binaries=binaries, datas=datas,
             hiddenimports=hidden, excludes=excludes, noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Fourfold",
          icon=str(ROOT / "fourframes" / "resources" / "icon.ico"),
          console=False, version=str(ROOT / "packaging" / "version_info.txt") if sys.platform == "win32" else None,
          upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="Fourfold", upx=False)
