@echo off
rem SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
rem SPDX-License-Identifier: LicenseRef-AllRightsReserved
rem PC-7 landing (FlightControl3D) under PPOKit: the studio opens the PC7 project of install\release.
rem Train, Evaluate and Inference run ppokit-run; View opens ppokit-viewer on the flight.
call "%~dp0Lancer_PPOKit_Studio.bat" Examples\FlightControl3D\projects\PC7
