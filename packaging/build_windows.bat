@echo off
rem Build Patchwork for Windows: dist\Patchwork-windows.zip (with dist\Patchwork\Patchwork.exe).
rem Needs Python 3.11 or newer (python.org installer, with the "py" launcher).
rem Set PYTHON to use another interpreter, e.g.  set PYTHON=C:\Python312\python.exe
setlocal
cd /d "%~dp0\.."
if "%PYTHON%"=="" set PYTHON=py -3

echo === Making a clean build environment in .build-venv
if exist .build-venv rmdir /s /q .build-venv
%PYTHON% -m venv .build-venv || goto :fail
set VPY=.build-venv\Scripts\python.exe
%VPY% -m pip install --upgrade pip || goto :fail
%VPY% -m pip install . pyinstaller || goto :fail

echo === Building
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
%VPY% -m PyInstaller --noconfirm --clean packaging\patchwork.spec || goto :fail

echo === Testing the build
start "" /wait dist\Patchwork\Patchwork.exe --selftest dist\selftest
if errorlevel 1 (
    type dist\selftest\selftest.log
    goto :fail
)
type dist\selftest\selftest.log

echo === Zipping
powershell -NoProfile -Command "Compress-Archive -Path dist\Patchwork -DestinationPath dist\Patchwork-windows.zip -Force" || goto :fail
echo.
echo Done: dist\Patchwork-windows.zip
exit /b 0

:fail
echo.
echo BUILD FAILED
exit /b 1
