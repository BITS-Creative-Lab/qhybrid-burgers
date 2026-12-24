@echo off
rem Council agent launcher. Double-click on any teammate's Windows laptop.
rem - Finds the qhybrid-burgers clone (this folder, or searched under the user profile).
rem - Pulls the latest main from GitHub, then starts agent\agentd.py.
rem - A second minimized window pulls main again every 5 minutes (fast-forward only),
rem   so merged PRs reach this laptop automatically.
rem - If the agent exits, it pulls and starts it again.
rem Needs once: setx COUNCIL_GH_TOKEN "<token>" and agent\config.json (copy of config.example.json).
setlocal
title Council Agent

if /i "%~1"=="puller" goto puller_entry

set "REPO="
if exist "%~dp0agent\agentd.py" set "REPO=%~dp0"
if not defined REPO if exist "%~dp0..\agent\agentd.py" set "REPO=%~dp0..\"
if not defined REPO call :search
if not defined REPO (
  echo Could not find the qhybrid-burgers clone ^(a folder with agent\agentd.py and .git^).
  echo Clone it first: git clone https://github.com/prady4the4bady/qhybrid-burgers.git
  pause
  exit /b 1
)
pushd "%REPO%"
set "REPO=%CD%"
echo Using clone: %REPO%

where git >nul 2>&1
if errorlevel 1 (
  echo git is not installed or not on PATH.
  pause
  exit /b 1
)

set "PY=python"
if exist "%REPO%\venv\Scripts\python.exe" set "PY=%REPO%\venv\Scripts\python.exe"
if exist "%REPO%\.venv\Scripts\python.exe" set "PY=%REPO%\.venv\Scripts\python.exe"

if not defined COUNCIL_GH_TOKEN (
  echo COUNCIL_GH_TOKEN is not set. Run once:  setx COUNCIL_GH_TOKEN "your_token"
  echo then close this window and start this file again.
  pause
  exit /b 1
)

if not exist "%REPO%\agent\config.json" (
  copy "%REPO%\agent\config.example.json" "%REPO%\agent\config.json" >nul
  echo Created agent\config.json. Set "worker_name" to something like yourname-laptop, save, close Notepad.
  notepad "%REPO%\agent\config.json"
)

start "Council auto-pull" /min cmd /c ""%~f0" puller "%REPO%""

:loop
call :pull
echo [%date% %time%] Starting agent...
"%PY%" "%REPO%\agent\agentd.py"
echo [%date% %time%] Agent exited with code %errorlevel%. Restarting in 15 seconds...
timeout /t 15 /nobreak >nul
goto loop

:puller_entry
set "REPO=%~2"
title Council auto-pull
:ploop
timeout /t 300 /nobreak >nul
call :pull
goto ploop

:pull
set "CUR="
for /f "delims=" %%B in ('git -C "%REPO%" rev-parse --abbrev-ref HEAD 2^>nul') do set "CUR=%%B"
if /i not "%CUR%"=="main" (
  echo [%date% %time%] Not on main ^(on %CUR%^); skipping pull.
  exit /b 0
)
git -C "%REPO%" pull --ff-only origin main
if errorlevel 1 echo [%date% %time%] Pull skipped ^(local changes, or no network^). Will retry.
exit /b 0

:search
for %%D in ("%USERPROFILE%\Documents" "%USERPROFILE%\Desktop" "%USERPROFILE%\Downloads" "%USERPROFILE%\source" "%USERPROFILE%\OneDrive" "%USERPROFILE%") do (
  if not defined REPO if exist %%D (
    for /f "delims=" %%F in ('dir /s /b "%%~D\agentd.py" 2^>nul') do call :consider "%%~dpF"
  )
)
exit /b 0

:consider
if defined REPO exit /b 0
echo %~1| find /i "council-work" >nul && exit /b 0
echo %~1| find /i "AppData" >nul && exit /b 0
if exist "%~1..\.git" if exist "%~1..\experiment" set "REPO=%~1..\"
exit /b 0
