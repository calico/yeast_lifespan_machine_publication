@echo off
setlocal enabledelayedexpansion
rem Windows launcher for the YLM acquisition GUI
rem (yeast_lifespan_machine.interfaces.main_acquisition_gui).
rem
rem Windows counterpart to bin/run.sh. It relies on the local database
rem (YLM_DB_PASSWORD)/config.json and can also drive the fully mocked instrument,
rem so the GUI can be run off a real instrument.
rem
rem Usage:
rem   bin\run.cmd                                     real HW + DB (the instrument)
rem   bin\run.cmd --mock_hardware                     mocked HW, DB scope "DEMO_YLM"
rem   bin\run.cmd --mock_hardware --mock_experiment   fully offline, no database
rem   bin\run.cmd --mock_hardware --real_display      mocked HW, REAL napari display
rem   bin\run.cmd --mock_experiment                   real HW + mocked experiment
rem
rem --real_display keeps the real napari display while hardware is mocked (needs a
rem windowing session). It is a run.cmd-only flag, not passed to Python.

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "YLM_REPO=%%~fI"
set "PYTHONPATH=%YLM_REPO%;%PYTHONPATH%"

set "mock_hardware=0"
set "mock_experiment=0"
set "real_display=0"
set "pyargs="

:parse
if "%~1"=="" goto after_parse
if /I "%~1"=="--mock_hardware" (
  set "mock_hardware=1"
  set "pyargs=!pyargs! %~1"
) else if /I "%~1"=="--mock_experiment" (
  set "mock_experiment=1"
  set "pyargs=!pyargs! %~1"
) else if /I "%~1"=="--real_display" (
  rem run.cmd-only: keep the real napari display while mocking hardware. The
  rem display is env-driven, so this flag is NOT forwarded to Python.
  set "real_display=1"
) else (
  set "pyargs=!pyargs! %~1"
)
shift
goto parse
:after_parse

rem The MOCK_YLM_* flags are read at import time
rem (hardware_control/lifespan_machine_scope.py), so they must be set before
rem Python starts. The display is mocked independently of the hardware; by
rem default --mock_hardware also mocks the display (headless-friendly), unless
rem --real_display is given.
if "%mock_hardware%"=="1" (
  set "MOCK_YLM_HARDWARE=True"
  rem Mocked hardware is DB-backed against the seeded demo scope (see
  rem database/ylm/maintenance/seed_demo_scope.py), matching the web demo.
  if not defined YLM_ACQ_SCOPE set "YLM_ACQ_SCOPE=DEMO_YLM"
  rem The demo scope's DB storage path is a container path (/usr/src/data/...).
  rem Override it to a host-writable dir under the repo's data/ folder (the same
  rem tree mounted into the containers) so the GUI can write snaps/state locally.
  if not defined YLM_ACQ_STORAGE set "YLM_ACQ_STORAGE=%YLM_REPO%\data\acq_demo"
  rem Network storage = the pipeline's raw-tif input, so acquired images feed
  rem straight into processing.
  if not defined YLM_ACQ_NET_STORAGE set "YLM_ACQ_NET_STORAGE=%YLM_REPO%\data\raw_tifs"
  if not exist "!YLM_ACQ_STORAGE!" mkdir "!YLM_ACQ_STORAGE!"
  if not exist "!YLM_ACQ_NET_STORAGE!" mkdir "!YLM_ACQ_NET_STORAGE!"
  if "%real_display%"=="1" (
    echo Using the real napari display ^(needs a windowing session^).>&2
  ) else (
    set "MOCK_YLM_DISPLAY=True"
  )
)

rem The database is used unless BOTH mocks are on. Point the ORM at the local
rem publication MySQL (same as docker-compose.publication.yml) so the GUI can
rem reach the DEMO_YLM scope + experiments. Any pre-set value is respected (e.g.
rem a real instrument pointing elsewhere).
if not "%mock_hardware%%mock_experiment%"=="11" (
  if not defined DJANGO_SETTINGS_MODULE set "DJANGO_SETTINGS_MODULE=ylm.settings"
  if not defined NO_IAP set "NO_IAP=1"
  if not defined YLM_DB_HOST set "YLM_DB_HOST=127.0.0.1"
  if not defined YLM_DB_PORT set "YLM_DB_PORT=3306"
  if not defined YLM_DB_USER set "YLM_DB_USER=root"
  if not defined YLM_DB_PASSWORD set "YLM_DB_PASSWORD=ylm_local"
  if not defined YLM_DB_NAME set "YLM_DB_NAME=experiments"
)

rem Activate the local virtualenv if present (Windows instrument install).
if exist "%YLM_REPO%\ylm_new\Scripts\activate.bat" call "%YLM_REPO%\ylm_new\Scripts\activate.bat"

python -m yeast_lifespan_machine.interfaces.main_acquisition_gui%pyargs%
endlocal
