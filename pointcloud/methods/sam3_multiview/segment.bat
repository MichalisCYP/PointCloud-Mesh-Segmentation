@echo off
rem SAM 3 multi-view on point clouds (.e57 .las .laz .ply .txt) (Windows). Usage:
rem   pointcloud\methods\sam3_multiview\segment.bat data\raw\scan.e57       one file
rem   pointcloud\methods\sam3_multiview\segment.bat data\raw\scans        every .e57 .las .laz .ply .txt in a folder
rem Results go to pointcloud\methods\sam3_multiview\results\<name>_<classes>\
rem Extra options are passed through, e.g.  segment.bat data\raw\scan.e57 --classes annfass --zoom 1.8
rem All options: .venv\Scripts\python.exe pointcloud\methods\sam3_multiview\segment.py --help
setlocal enabledelayedexpansion
set "REPO=%~dp0..\..\..\"
set "PY=%REPO%.venv\Scripts\python.exe"
if not exist "%PY%" ( echo Run envs\sam3\install.bat first. & exit /b 1 )
if "%~1"=="" ( echo Usage: segment.bat ^<file or folder^> [options] & exit /b 1 )

set "IN=%~1"
shift
set "EXTRA="
:collect
if "%~1"=="" goto run
set "EXTRA=!EXTRA! %1"
shift
goto collect

:run
if exist "%IN%\*" (
  for %%E in (e57 las laz ply txt) do (
    for %%F in ("%IN%\*.%%E") do (
      echo %%~nF | findstr /i /c:".converted" >nul || call :one "%%~fF"
    )
  )
) else (
  call :one "%IN%"
)
echo Done. Results are in pointcloud\methods\sam3_multiview\results\
exit /b 0

:one
echo === %~n1 ===
"%PY%" "%~dp0segment.py" "%~1" --save-views %EXTRA%
exit /b 0
