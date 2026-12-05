@echo off
rem ppokit-studio (PPOStudio): open, create, train and run PPOKit projects.
rem Without argument: the start screen (open a folder, new project, recent projects).
rem A project folder as argument opens it directly.
rem ppokit-studio comes from the PPOStudio release that configuring build/release downloads;
rem the registry of build/release lets it and ppokit-run find the examples' DLLs by name.
setlocal
cd /d "%~dp0"
set "STUDIO_EXECUTABLE=%~dp0build\release\_deps\ppostudio-src\bin\ppokit-studio.exe"
set "PPOKIT_PROGRAM_REGISTRY=%~dp0build\release\ppokit_programs_Release.txt"
if not exist "%STUDIO_EXECUTABLE%" (
    echo [STUDIO] ppokit-studio introuvable. Configurez build/release puis relancez :
    echo [STUDIO]   cmake -S . -B build/release -G "Visual Studio 17 2022" -A x64
    pause
    exit /b 1
)
start "" "%STUDIO_EXECUTABLE%" %*
exit /b 0
