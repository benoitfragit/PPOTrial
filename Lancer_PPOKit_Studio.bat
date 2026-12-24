@echo off
rem SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
rem SPDX-License-Identifier: LicenseRef-AllRightsReserved
rem ppokit-studio (PPOStudio): open, create, train and run PPOKit projects.
rem Without argument: the start screen (open a folder, new project, recent projects).
rem A project folder as argument opens it directly.
rem By default ppokit-studio is built from the pinned PPOStudio tag through FetchContent. The verified
rem PPOStudio 0.2.1 binary package remains a fallback for an explicitly empty source ref.
rem Each project finds its DLLs beside its project.json (cmake --install, component projects).
setlocal
cd /d "%~dp0"
set "STUDIO_EXECUTABLE=%~dp0build\release\_deps\ppostudio_source-build\studio\Release\ppokit-studio.exe"
if not exist "%STUDIO_EXECUTABLE%" (
    set "STUDIO_EXECUTABLE=%~dp0build\release\_deps\ppostudio-src\bin\ppokit-studio.exe"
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
