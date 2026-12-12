@echo off
rem ppokit-studio (PPOStudio): open, create, train and run PPOKit projects.
rem Without argument: the start screen (open a folder, new project, recent projects).
rem A project folder as argument opens it directly.
rem By default ppokit-studio comes from the PPOStudio 0.2.1 package. A build configured with
rem PPO_PPOSTUDIO_SOURCE_REF uses the executable built from that source instead.
rem Each project finds its DLLs beside its project.json (cmake --install, component projects).
setlocal
cd /d "%~dp0"
set "STUDIO_EXECUTABLE=%~dp0build\release\_deps\ppostudio-src\bin\ppokit-studio.exe"
if not exist "%STUDIO_EXECUTABLE%" (
    set "STUDIO_EXECUTABLE=%~dp0build\release\_deps\ppostudio_source-build\Release\ppokit-studio.exe"
)
if not exist "%STUDIO_EXECUTABLE%" (
    echo [STUDIO] ppokit-studio introuvable. Configurez build/release puis relancez :
    echo [STUDIO]   cmake -S . -B build/release -G "Visual Studio 17 2022" -A x64
    pause
    exit /b 1
)
rem The DLLs that build/release compiled, beside their projects.
cmake --install build/release --config Release --component projects
if errorlevel 1 (
    echo [STUDIO] Installation des DLL de projets impossible.
    pause
    exit /b 1
)
start "" "%STUDIO_EXECUTABLE%" %*
exit /b 0
