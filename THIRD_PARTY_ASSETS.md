# Third-Party Assets

This repository uses third-party simulation assets that are not covered by the
license of the project source code.

## FlightControl3D simulation data

FetchContent pins JSBSim 1.3.3 at `66f7fafc07fe13e7ede9db20873030fed2881713`.
The JSBSim library declares LGPL. The original T-6 folder, engine/system XML
notices and JSBSim `COPYING` are preserved when staged under the build's
FlightControl3D data. The T-6 model's own notice restricts its use and sale.
These upstream simulation assets are not relicensed under PPOTrial's license.

## Cloudbreak simulation data

Cloudbreak's game aircraft, called `jet` in the game, is flown by a flight model that the
build stages from the same pinned JSBSim sources under the game's own name: JSBSim's
`aircraft/f16` folder (copied as `aircraft/jet`, its description file renamed `jet.xml`)
and `engine/F100-PW-229.xml`. Nothing of them is stored in this repository. The model's
file header declares the GPL and states that it was made from publicly available data and
is in no way related to the manufacturer of the real aircraft; that header is kept as it
is in the staged copy. Only the flight dynamics are used: the game's weapon, sensors and
tactics are simple game rules of its own. These upstream assets are not relicensed under
PPOTrial's license.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
