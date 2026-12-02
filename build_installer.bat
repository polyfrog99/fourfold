@echo off
rem Builds dist\Fourfold-Setup-<version>.exe on this PC.
rem Needs: install.bat run once, and Inno Setup 6 (https://jrsoftware.org/isdl.php).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo First run install.bat
  pause & exit /b 1
)
call .venv\Scripts\activate.bat
python -m pip install -r requirements-build.txt || (echo Installing build tools failed. & pause & exit /b 1)
for /f %%v in ('python packaging\make_version_info.py') do set VERSION=%%v
python -m PyInstaller packaging\fourfold.spec --noconfirm || (echo PyInstaller failed. & pause & exit /b 1)
start /wait "" dist\Fourfold\Fourfold.exe --selftest dist\selftest.txt
type dist\selftest.txt
set ISCC="%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not exist %ISCC% set ISCC="%LocalAppData%\Programs\Inno Setup 6\ISCC.exe"
if not exist %ISCC% (
  echo Inno Setup 6 was not found. The app folder is in dist\Fourfold.
  pause & exit /b 1
)
%ISCC% /DAppVersion=%VERSION% packaging\installer.iss || (echo Inno Setup failed. & pause & exit /b 1)
echo.
echo Installer: dist\Fourfold-Setup-%VERSION%.exe
pause
