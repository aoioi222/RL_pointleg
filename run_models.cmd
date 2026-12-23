@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONPATH=%CD%\src;%CD%\mjlab\src;%CD%\sim2sim_all_work"
set "POINTLEG_XML=%CD%\mjcf\pointleg.xml"
set "CUDA_VISIBLE_DEVICES=-1"
set "TEMP=%CD%\.runtime"
if not exist "%TEMP%" mkdir "%TEMP%"
set "TMP=%TEMP%"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=E:\Anaconda\envs\rc-pointleg\python.exe"
if not exist "%PY%" set "PY=%~dp0..\RC_WheelLeg-main\05_software\train\rc_mjlab\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -B -u sim2sim_all_work\sim2sim.py --task PointLeg-Flat-v0 --multi-policy --scene sim2sim_all_work\terrain\scene_terrain.xml --duration 0 %*
set "rc=%errorlevel%"
popd
exit /b %rc%