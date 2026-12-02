"""Writes packaging/version_info.txt (Windows file properties) from fourframes.__version__."""
from pathlib import Path
import re

root = Path(__file__).resolve().parent.parent
version = re.search(r'__version__ = "([^"]+)"', (root / "fourframes" / "__init__.py").read_text()).group(1)
nums = tuple(int(x) for x in (version.split(".") + ["0"] * 4)[:4])
(root / "packaging" / "version_info.txt").write_text(f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers={nums}, prodvers={nums}, mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1,
                    subtype=0x0, date=(0, 0)),
  kids=[StringFileInfo([StringTable('040904B0', [
          StringStruct('CompanyName', 'Fourfold'),
          StringStruct('FileDescription', 'Fourfold'),
          StringStruct('FileVersion', '{version}'),
          StringStruct('InternalName', 'Fourfold'),
          StringStruct('OriginalFilename', 'Fourfold.exe'),
          StringStruct('ProductName', 'Fourfold'),
          StringStruct('ProductVersion', '{version}')])]),
        VarFileInfo([VarStruct('Translation', [1033, 1200])])])
""", encoding="utf-8")
print(version)
