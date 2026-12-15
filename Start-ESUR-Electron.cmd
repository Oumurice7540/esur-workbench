@echo off
setlocal
pushd "%~dp0desktop-electron" || exit /b 1
if not defined ESUR_WORKBENCH_PYTHON set "ESUR_WORKBENCH_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%ESUR_WORKBENCH_PYTHON%" (
  echo Missing Python environment. See README.md.
  popd
  exit /b 1
)
if not exist "node_modules\electron\package.json" (
  call npm.cmd ci
  if errorlevel 1 goto failed
)
call npm.cmd run build
if errorlevel 1 goto failed
call npm.cmd start
if errorlevel 1 goto failed
popd
exit /b 0
:failed
popd
exit /b 1
