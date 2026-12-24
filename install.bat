@echo off
setlocal
REM HormigaAI one-command installer for Windows.
REM Download this file and double-click it, or run: install.bat

set REPO_URL=https://github.com/dunkelness/hormigaai.git
if "%HORMIGA_DIR%"=="" set HORMIGA_DIR=hormigaai

where git >nul 2>nul
if errorlevel 1 (
  echo Missing Git. Install Git for Windows from https://git-scm.com/download/win
  pause
  exit /b 1
)

where py >nul 2>nul
if not errorlevel 1 (
  set PYTHON=py -3
) else (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Missing Python 3. Install it from https://www.python.org/downloads/windows/
    pause
    exit /b 1
  )
  set PYTHON=python
)

if exist "%HORMIGA_DIR%\.git" (
  echo Updating HormigaAI in %HORMIGA_DIR%
  git -C "%HORMIGA_DIR%" pull --ff-only
) else if exist "%HORMIGA_DIR%" (
  echo %HORMIGA_DIR% already exists and is not a git checkout.
  echo Set HORMIGA_DIR to another folder and run again.
  pause
  exit /b 1
) else (
  echo Cloning HormigaAI into %HORMIGA_DIR%
  git clone "%REPO_URL%" "%HORMIGA_DIR%"
)

cd /d "%HORMIGA_DIR%"
echo Starting HormigaAI...
%PYTHON% hormiga.py %*
pause
