@echo off
rem SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
rem SPDX-License-Identifier: LicenseRef-AllRightsReserved
rem ppokit-studio (PPOStudio): open, create, train and run PPOKit projects.
rem Without argument: the start screen (open a folder, new project, recent projects).
rem A project folder as argument opens it directly.
rem ppokit-studio comes with the PPOStudio SDK that configuring build/release downloads (cmake/PPOStudio.cmake).
rem Each project finds its DLLs in its runtime folder (cmake --install, component projects).
setlocal
cd /d "%~dp0"
set "STUDIO_EXECUTABLE=%~dp0build\release\ppostudio\bin\ppokit-studio.exe"
if not exist "%STUDIO_EXECUTABLE%" (
    echo [STUDIO] ppokit-studio introuvable. Configurez build/release puis relancez :
    echo [STUDIO]   cmake -S . -B build/release -G "Visual Studio 17 2022" -A x64
    echo [STUDIO]   cmake --build build/release --config Release
    pause
    exit /b 1
)
rem The DLLs of the projects: compiled if a source changed, then copied in the runtime folder of each project.
cmake --build build/release --config Release --target project_dlls
if not errorlevel 1 cmake --install build/release --config Release --component projects
if errorlevel 1 (
    echo [STUDIO] Compilation ou installation des DLL de projets impossible.
    pause
    exit /b 1
)
start "" "%STUDIO_EXECUTABLE%" %*
exit /b 0
