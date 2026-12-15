@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "ESUR_WORKBENCH_ROOT=%CD%"
if not defined ESUR_WORKBENCH_PYTHON set "ESUR_WORKBENCH_PYTHON=%CD%\.venv\Scripts\python.exe"
if not exist "%ESUR_WORKBENCH_PYTHON%" (
  echo Missing Python environment. See README.md.
  popd
  exit /b 1
)
if not defined ESUR_GPUI_WORKSPACE set "ESUR_GPUI_WORKSPACE=%LOCALAPPDATA%\ESURWorkbench\team-gpui-workspace"
cargo run --locked --manifest-path desktop-gpui\Cargo.toml -p esur-app --bin esur-workbench-gpui
set "code=%errorlevel%"
popd
exit /b %code%
