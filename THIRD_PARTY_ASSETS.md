# Third-Party Assets

PPOTrial builds on programs, libraries and flight models made by others. The [license](LICENSE) of this repository does not cover
them: each one keeps its own. None of them is stored here. The first configuration of the build downloads them.

## Libraries and programs

| Name | Version | Used by | License | Pinned in |
|---|---|---|---|---|
| [PPOStudio](https://benoitfragit.github.io/ppostudio-production/) | `PPOSTUDIO_VERSION` in the file of the last column | every project | PolyForm Noncommercial 1.0.0: free for noncommercial use | [cmake/PPOStudio.cmake](cmake/PPOStudio.cmake) |
| [nlohmann/json](https://github.com/nlohmann/json) | 3.12.0 | every project | MIT | comes with PPOStudio |
| [JSBSim](https://github.com/JSBSim-Team/jsbsim) | 1.3.3, commit `66f7fafc07fe13e7ede9db20873030fed2881713` | FlightControl3D, Cloudbreak | GNU LGPL 2.1 (its `COPYING` file) | [cmake/JSBSim.cmake](cmake/JSBSim.cmake) |
| [EnTT](https://github.com/skypjack/entt) | 3.16.0, commit `b4e58bdd364ad72246c123a0c28538eab3252672` | Airspace, BlueDefense | MIT | [cmake/EnTT.cmake](cmake/EnTT.cmake) |

The license of PPOStudio and the notices of the components inside it are in `<build>/ppostudio/share/doc/PPOStudio`.

## Flight models

The aircraft come from the same JSBSim sources. The build copies their files to `<build>/resources/jsbsim`, headers included, with the
`COPYING` file of JSBSim. Only the flight dynamics are used.

| Aircraft | Files of JSBSim | What the header of the model says |
|---|---|---|
| T-6, in FlightControl3D | `aircraft/t6texan2`, `engine/PT6A-68.xml`, `engine/direct.xml` | for educational and entertainment purposes only; not endorsed by the manufacturer; **not to be sold** |
| PC-7, in FlightControl3D | `aircraft/pc7`, which holds its engine and its propeller | for educational and entertainment purposes only; not endorsed by the manufacturer |
| Cessna 172P, in FlightControl3D | `aircraft/c172p`, `engine/eng_io320.xml`, `engine/prop_75in2f.xml` | for educational and entertainment purposes only; not endorsed by the manufacturer; **not to be sold** |
| A-4, in FlightControl3D | `aircraft/A4`, `engine/J52.xml`, `engine/direct.xml` | the same as the Cessna 172P |
| T-37, in FlightControl3D | `aircraft/T37`, `engine/J69-T25.xml`, `engine/direct.xml` | the same as the Cessna 172P |
| OV-10, in FlightControl3D | `aircraft/OV10`, `engine/T76.xml`, `engine/direct.xml` | the same as the Cessna 172P |
| `jet`, in Cloudbreak | `aircraft/f16`, copied as `aircraft/jet` with `f16.xml` renamed `jet.xml`; `engine/F100-PW-229.xml`, `engine/direct.xml` | GNU GPL; made from publicly available data; in no way related to the manufacturer of the real aircraft |

The build also copies `systems/GNCUtilities.xml`, by Jon Berndt, from the same sources.

The weapon, the sensors and the tactics of Cloudbreak are simple rules of the game: they come from no real system.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
