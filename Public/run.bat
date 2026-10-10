@echo off
setlocal EnableExtensions DisableDelayedExpansion

rem Always run beside simulate.py, including when this directory contains spaces.
pushd "%~dp0" >nul 2>&1
set "SPGG_RUN_EXIT=%errorlevel%"
if not "%SPGG_RUN_EXIT%"=="0" goto directory_error

set "SPGG_RUN_INSTALL=0"
set "SPGG_RUN_PREFIX="
if /I "%~1"=="--install" set "SPGG_RUN_INSTALL=1"

rem Installation always targets the local virtual environment.
if "%SPGG_RUN_INSTALL%"=="1" if exist ".venv\Scripts\python.exe" goto local_python
if defined SPGG_PYTHON goto override_python
if exist ".venv\Scripts\python.exe" goto local_python
where python >nul 2>&1
if not errorlevel 1 goto path_python
goto try_py

:override_python
set "SPGG_RUN_PYTHON=%SPGG_PYTHON:"=%"
set "SPGG_RUN_SOURCE=override"
goto check_version

:local_python
set "SPGG_RUN_PYTHON=%~dp0.venv\Scripts\python.exe"
set "SPGG_RUN_SOURCE=venv"
goto check_version

:path_python
set "SPGG_RUN_PYTHON=python"
set "SPGG_RUN_SOURCE=path"
goto check_version

:try_py
where py >nul 2>&1
if errorlevel 1 goto no_python
set "SPGG_RUN_PYTHON=py"
set "SPGG_RUN_PREFIX=-3"
set "SPGG_RUN_SOURCE=launcher"

:check_version
"%SPGG_RUN_PYTHON%" %SPGG_RUN_PREFIX% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
set "SPGG_RUN_EXIT=%errorlevel%"
if "%SPGG_RUN_EXIT%"=="0" goto prepare_environment
if "%SPGG_RUN_SOURCE%"=="path" goto try_py
echo ERROR: Python 3.10 or newer is required.
echo Set SPGG_PYTHON to the full path of a suitable Python executable.
goto finish

:no_python
set "SPGG_RUN_EXIT=1"
echo ERROR: Python 3.10 or newer was not found.
echo Install Python or set SPGG_PYTHON to its executable path.
goto finish

:prepare_environment
if "%SPGG_RUN_INSTALL%"=="0" goto check_dependencies
if exist ".venv\Scripts\python.exe" goto install_dependencies
"%SPGG_RUN_PYTHON%" %SPGG_RUN_PREFIX% -m venv ".venv"
set "SPGG_RUN_EXIT=%errorlevel%"
if not "%SPGG_RUN_EXIT%"=="0" goto finish

:install_dependencies
set "SPGG_RUN_PYTHON=%~dp0.venv\Scripts\python.exe"
set "SPGG_RUN_PREFIX="
"%SPGG_RUN_PYTHON%" -m pip install -r requirements.txt
set "SPGG_RUN_EXIT=%errorlevel%"
if not "%SPGG_RUN_EXIT%"=="0" goto finish

:check_dependencies
"%SPGG_RUN_PYTHON%" %SPGG_RUN_PREFIX% -c "import importlib.util; raise SystemExit(0 if all(importlib.util.find_spec(name) is not None for name in ('numpy', 'torch')) else 1)" >nul 2>&1
set "SPGG_RUN_EXIT=%errorlevel%"
if "%SPGG_RUN_EXIT%"=="0" goto simulate
echo ERROR: The selected Python needs numpy and torch.
echo Run: run.bat --install
goto finish

:simulate
rem Keep %%* untouched: SHIFT does not remove arguments from %%*.
rem Python removes only a leading --install and preserves each remaining argument.
rem User arguments follow the defaults, so repeated options override those defaults.
"%SPGG_RUN_PYTHON%" %SPGG_RUN_PREFIX% -c "import runpy,sys; args=sys.argv[1:]; args=args[1:] if args and args[0].lower()=='--install' else args; sys.argv=['simulate.py','--policy','all','--topology','all','--steps','5']+args; runpy.run_path('simulate.py',run_name='__main__')" %*
set "SPGG_RUN_EXIT=%errorlevel%"

:finish
popd
endlocal & exit /b %SPGG_RUN_EXIT%

:directory_error
echo ERROR: Could not enter the directory containing run.bat.
endlocal & exit /b %SPGG_RUN_EXIT%
