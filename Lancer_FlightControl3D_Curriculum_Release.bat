@echo off
rem SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
rem SPDX-License-Identifier: LicenseRef-AllRightsReserved
rem FlightControl3D under PPOKit: one network lands six aircraft. The studio opens the Fleet project of install\release.
rem Train, Evaluate and Inference run ppokit-run; View opens ppokit-viewer on the flight.
call "%~dp0Lancer_PPOKit_Studio.bat" Examples\FlightControl3D\projects\Fleet
