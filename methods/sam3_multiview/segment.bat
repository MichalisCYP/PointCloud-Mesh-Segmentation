@echo off
rem Segment point clouds and meshes with the sam3_multiview method (Windows). Usage:
rem   methods\sam3_multiview\segment.bat my_scan.las     one file
rem   methods\sam3_multiview\segment.bat D:\scans        every .ply .las .laz .e57 .txt .obj .glb .fbx in a folder
rem Results go to methods\sam3_multiview\results\<name>_<classes>\  (open the .ply files in CloudCompare or MeshLab)
rem Extra options are passed through, e.g.  segment.bat scan.e57 --classes annfass --zoom 1.8
rem All options: .venv\Scripts\python.exe methods\sam3_multiview\segment.py --help
setlocal enabledelayedexpansion
set "REPO=%~dp0..\..\"
set "PY=%REPO%.venv\Scripts\python.exe"
if not exist "%PY%" ( echo Run methods\sam3_multiview\install.bat first. & exit /b 1 )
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
  for %%E in (ply las laz e57 txt obj glb gltf fbx) do (
    for %%F in ("%IN%\*.%%E") do (
      echo %%~nF | findstr /i /c:".converted" >nul || call :one "%%~fF"
    )
  )
) else (
  call :one "%IN%"
)
echo Done. Results are in methods\sam3_multiview\results\ (preview.jpg, points_labelled.ply, mesh_labelled.glb).
exit /b 0

:one
echo === %~n1 ===
"%PY%" "%~dp0segment.py" "%~1" --save-views %EXTRA%
exit /b 0
