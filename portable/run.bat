@echo off
rem Roop Ultimate -- zero-install launcher for Windows.
rem
rem Needs no system Python, Conda or Pinokio. Everything lives under
rem portable\runtime\: a standalone uv binary, a uv-managed CPython 3.10 and a
rem venv built from it. The first run downloads what portable\vendor\ and
rem portable\wheels\ do not already hold (see portable\README.md); later runs
rem start immediately.
rem
rem   run.bat                                   start the React UI
rem   run.bat --benchmark --benchmark-mode regression
rem   run.bat --setup-only | --reinstall | --offline | --online | --build-bundle
setlocal EnableExtensions
set "PORTABLE=%~dp0"
set "PORTABLE=%PORTABLE:~0,-1%"
set "RT=%PORTABLE%\runtime"
set "UV_VERSION=0.8.22"
set "UV_ARCHIVE=uv-x86_64-pc-windows-msvc.zip"
rem SHA-256 of that archive (astral-sh/uv release %UV_VERSION%); checked before it is unpacked.
set "UV_SHA256=5049375aa2a5162f132b2c1cb992e25d42d47d934cab8c174dbe6f60973dcc12"
set "UV_DIR=%RT%\uv"
set "UV_EXE=%UV_DIR%\uv.exe"
rem Keep uv and Python inside the portable tree and away from any system Python.
set "UV_PYTHON_INSTALL_DIR=%RT%\python"
set "UV_PYTHON_PREFERENCE=only-managed"
set "UV_NO_CONFIG=1"
if not defined UV_CACHE_DIR set "UV_CACHE_DIR=%RT%\uv-cache"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "ROOP_PORTABLE_UV=%UV_EXE%"
rem Windows' own bsdtar/curl, NOT whatever is first on PATH: Git for Windows
rem puts GNU tar there, which reads "G:\..." as a remote host and fails.
set "TAR=%SystemRoot%\System32\tar.exe"
set "CURL=%SystemRoot%\System32\curl.exe"

rem A bundle means offline unless --online, matching bootstrap.py, so no step before it goes online.
set "IS_OFFLINE=0"
if exist "%PORTABLE%\wheels\bundle.json" set "IS_OFFLINE=1"
for %%A in (%*) do if /i "%%~A"=="--online" set "IS_OFFLINE=0"
for %%A in (%*) do if /i "%%~A"=="--offline" set "IS_OFFLINE=1"

if exist "%UV_EXE%" goto have_uv
if not exist "%UV_DIR%" mkdir "%UV_DIR%"
if exist "%PORTABLE%\vendor\%UV_ARCHIVE%" (
  echo [portable] unpacking bundled uv %UV_VERSION%
  call :verify_uv "%PORTABLE%\vendor\%UV_ARCHIVE%" || goto fail
  "%TAR%" -xf "%PORTABLE%\vendor\%UV_ARCHIVE%" -C "%UV_DIR%" || goto fail
) else (
  if "%IS_OFFLINE%"=="1" (
    echo [portable] offline mode: bundled uv %UV_ARCHIVE% not found in portable\vendor\
    goto fail
  )
  echo [portable] downloading uv %UV_VERSION%
  "%CURL%" -fL --retry 3 -o "%UV_DIR%\%UV_ARCHIVE%" "https://github.com/astral-sh/uv/releases/download/%UV_VERSION%/%UV_ARCHIVE%" || goto fail
  call :verify_uv "%UV_DIR%\%UV_ARCHIVE%" || goto fail
  "%TAR%" -xf "%UV_DIR%\%UV_ARCHIVE%" -C "%UV_DIR%" || goto fail
  del "%UV_DIR%\%UV_ARCHIVE%"
)
if not exist "%UV_EXE%" (
  echo [portable] uv.exe was not found after unpacking %UV_ARCHIVE%
  goto fail
)

:have_uv
if exist "%RT%\venv\Scripts\python.exe" goto have_venv
echo [portable] creating the Python 3.10 environment
if "%IS_OFFLINE%"=="1" (
  "%UV_EXE%" venv "%RT%\venv" --python 3.10 --offline --no-python-downloads || goto fail
) else (
  "%UV_EXE%" venv "%RT%\venv" --python 3.10 || goto fail
)

:have_venv
"%RT%\venv\Scripts\python.exe" "%PORTABLE%\bootstrap.py" %*
exit /b %ERRORLEVEL%

:verify_uv
"%SystemRoot%\System32\certutil.exe" -hashfile %1 SHA256 | "%SystemRoot%\System32\findstr.exe" /i /c:"%UV_SHA256%" >nul
if errorlevel 1 (
  echo [portable] SHA-256 mismatch for %~nx1; expected %UV_SHA256%. Delete it and retry, or fetch it from a trusted source.
  exit /b 1
)
exit /b 0

:fail
echo [portable] bootstrap failed -- see the messages above.
exit /b 1
