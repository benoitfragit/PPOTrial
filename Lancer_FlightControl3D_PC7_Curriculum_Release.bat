@echo off
rem SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
rem SPDX-License-Identifier: LicenseRef-AllRightsReserved
rem PC-7 landing (FlightControl3D) under PPOKit: the studio opens the PC7 project.
rem Train, Evaluate and Inference run ppokit-run; View opens ppokit-viewer on the flight.
rem The programs come with the PPOStudio SDK that configuring build/release downloads (cmake/PPOStudio.cmake);
rem the FlightControl3D DLLs are installed beside the project (cmake --install, component projects).
setlocal
cd /d "%~dp0"
set "STUDIO_EXECUTABLE=%~dp0build\release\ppostudio\bin\ppokit-studio.exe"
set "PC7_PROJECT=%~dp0Examples\FlightControl3D\projects\PC7"
echo [PC7] Construction incrementale Release des bibliotheques FlightControl3D...
cmake --build build/release --config Release --target flight_environment flight_visualiser
if not errorlevel 1 cmake --install build/release --config Release --component projects
if errorlevel 1 (
    echo [PC7] Echec de la compilation. Configurez build/release puis relancez.
    pause
    exit /b 1
)
start "" "%STUDIO_EXECUTABLE%" "%PC7_PROJECT%"
exit /b 0
