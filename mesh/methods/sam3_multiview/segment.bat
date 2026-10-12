@echo off
rem SAM 3 multi-view on meshes (.obj .glb .gltf .ply .fbx) (Windows). Usage:
rem   mesh\methods\sam3_multiview\segment.bat data\raw\building.fbx       one file
rem   mesh\methods\sam3_multiview\segment.bat data\raw\meshes       every .obj .glb .gltf .fbx .ply in a folder
rem Results go to mesh\methods\sam3_multiview\results\<name>_<classes>\
rem Extra options are passed through, e.g.  segment.bat data\raw\building.fbx --classes annfass
rem All options: .venv\Scripts\python.exe mesh\methods\sam3_multiview\segment.py --help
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
  for %%E in (obj glb gltf fbx ply) do (
    for %%F in ("%IN%\*.%%E") do (
      echo %%~nF | findstr /i /c:".converted" >nul || call :one "%%~fF"
    )
  )
) else (
  call :one "%IN%"
)
echo Done. Results are in mesh\methods\sam3_multiview\results\
exit /b 0

:one
echo === %~n1 ===
"%PY%" "%~dp0segment.py" "%~1" --save-views %EXTRA%
exit /b 0
