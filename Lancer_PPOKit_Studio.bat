@echo off
rem SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
rem SPDX-License-Identifier: LicenseRef-AllRightsReserved
rem ppokit-studio (PPOStudio): open, create, train and run PPOKit projects.
rem Without argument: the start screen (open a folder, new project, recent projects).
rem A project folder as argument opens it directly: Examples\FlightControl3D\projects\Fleet is the one of
rem install\release, a copy of the repository's with its DLLs (cmake\Install.cmake). What is trained or
rem changed there stays there, and this launcher never overwrites it.
setlocal
cd /d "%~dp0"
if not exist "build\release\CMakeCache.txt" (
    echo [STUDIO] Configurez build/release puis relancez :
    echo [STUDIO]   cmake -S . -B build/release -G "Visual Studio 17 2022" -A x64
    pause
    exit /b 1
)
rem The DLLs of the projects, compiled if a source changed, then the studio and the projects, copied if they changed.
cmake --build build/release --config Release --target project_dlls
if not errorlevel 1 cmake --install build/release --config Release --prefix "%~dp0install\release"
if errorlevel 1 (
    echo [STUDIO] Compilation ou installation impossible. Si le studio est ouvert, fermez-le puis relancez.
    pause
    exit /b 1
)
cd /d "%~dp0install\release"
start "" "%~dp0install\release\bin\ppokit-studio.exe" %*
exit /b 0
