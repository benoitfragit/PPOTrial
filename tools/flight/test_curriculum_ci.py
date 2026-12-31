# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""Check the current FlightControl3D workflows and Studio launchers."""

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
T6 = ROOT / "Examples" / "FlightControl3D" / "projects" / "T6"


class RepositoryWiringTests(unittest.TestCase):
    def test_workflow_trains_the_t6_with_ppokit_run_until_validated(self):
        workflow = (ROOT / ".github" / "workflows" / "flight-control-training.yml").read_text()
        self.assertIn("-DCMAKE_BUILD_TYPE=Release", workflow)
        self.assertIn("FLIGHT_PROJECT: T6", workflow)
        self.assertNotIn("PC7", workflow)
        self.assertIn('ppokit-run train --project "build/flight-training/$FLIGHT_PROJECT"', workflow)
        self.assertIn("--until-passed validation", workflow)
        self.assertIn("--max-seconds", workflow)
        self.assertIn("name: flight-control-training-T6", workflow)
        self.assertIn("build/flight-training/T6/checkpoints/**", workflow)
        self.assertNotIn("curriculum_ci.py", workflow)

    def test_t6_workflow_can_start_from_scratch(self):
        workflow = (ROOT / ".github" / "workflows" / "flight-control-training.yml").read_text()
        self.assertIn("from_scratch:", workflow)
        self.assertIn('if [ "$FROM_SCRATCH" = "true" ]; then start=(--fresh); fi', workflow)
        self.assertIn('--max-seconds 16800 "${start[@]}"', workflow)
        # A fresh start and the artifact of an earlier run exclude each other.
        self.assertIn("it cannot be combined with resume_run_id", workflow)
        # The repository's run, archived by --fresh, is not part of the resumable artifact.
        self.assertIn("!build/flight-training/T6/checkpoints/archive/**", workflow)

    def test_t6_workflow_confirms_on_independent_seeds(self):
        workflow = (ROOT / ".github" / "workflows" / "flight-control-training.yml").read_text()
        self.assertIn("confirm_only:", workflow)
        self.assertIn("if: ${{ !inputs.confirm_only }}", workflow)
        self.assertIn("--suite confirmation --model LATEST", workflow)
        self.assertIn("it needs resume_run_id and excludes from_scratch", workflow)
        validation = json.loads((T6 / "eval" / "validation.json").read_text())
        confirmation = json.loads((T6 / "eval" / "confirmation.json").read_text())
        # Same criteria as the validation (its gates and its goal), on other and more seeds.
        self.assertEqual(confirmation["gates"], {**validation["gates"], **validation["goal"]})
        self.assertEqual(confirmation["policy"], validation["policy"])
        first, count = validation["seeds"]["first"], validation["seeds"]["count"]
        seeds = range(confirmation["seeds"]["first"], confirmation["seeds"]["first"] + confirmation["seeds"]["count"])
        self.assertGreaterEqual(len(seeds), 100)
        self.assertFalse(set(seeds) & set(range(first, first + count)))
        # It neither runs during a training nor ranks the BEST.
        self.assertNotIn("during_training", confirmation)
        self.assertNotIn("best", confirmation)

    def test_pc7_workflow_is_isolated_from_the_t6(self):
        workflow = (ROOT / ".github" / "workflows" / "flight-control-pc7-training.yml").read_text()
        self.assertIn("-DCMAKE_BUILD_TYPE=Release", workflow)
        self.assertIn("flight-pc7-curriculum", workflow)
        self.assertIn("flight-pc7-resume-", workflow)
        self.assertIn("group: flight-control-pc7-training-", workflow)
        self.assertIn("cp -r Examples/FlightControl3D/projects/PC7 build/flight-pc7-training/PC7", workflow)
        self.assertIn("ppokit-run train --project build/flight-pc7-training/PC7", workflow)
        self.assertIn("--until-passed validation", workflow)
        self.assertIn("name: flight-control-pc7-training", workflow)
        self.assertIn("build/flight-pc7-training/PC7/checkpoints/**", workflow)
        self.assertNotIn("projects/T6", workflow)
        self.assertNotIn("FlightControlHeadless", workflow)
        self.assertNotIn("curriculum_ci.py", workflow)

    def test_launchers_open_their_installed_project_in_the_studio(self):
        studio = (ROOT / "Lancer_PPOKit_Studio.bat").read_text()
        self.assertLess(studio.index("--target project_dlls"), studio.index("cmake --install build/release"))
        self.assertIn('--prefix "%~dp0install\\release"', studio)
        self.assertIn('cd /d "%~dp0install\\release"\nstart "" "%~dp0install\\release\\bin\\ppokit-studio.exe" %*', studio)
        for launcher_name, project in (("Lancer_FlightControl3D_Curriculum_Release.bat", "T6"),
                                       ("Lancer_FlightControl3D_PC7_Curriculum_Release.bat", "PC7")):
            folder = f"Examples/FlightControl3D/projects/{project}"
            self.assertTrue((ROOT / folder).is_dir())
            self.assertIn('call "%~dp0Lancer_PPOKit_Studio.bat" ' + folder.replace("/", "\\"),
                          (ROOT / launcher_name).read_text())

if __name__ == "__main__":
    unittest.main()
