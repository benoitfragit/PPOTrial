# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""Deterministic smoke tests for the dependency-free MAPPO telemetry report."""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mappo_metrics import (
    FIELDS, evaluation_loss_summary, evaluation_summary, read_eval_episodes,
    read_eval_losses, read_journal_rows, read_optimizer_updates, read_rows,
    sparkline, summary,
    write_chart, write_loss_csv, write_optimizer_csv,
)


class MappoMetricsTests(unittest.TestCase):
    def test_empty_run_still_renders(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(read_rows(root / "missing.csv"), [])
            image = root / "figure.svg"
            write_chart([], image)
            self.assertIn("No telemetry samples", image.read_text(encoding="utf-8"))
            self.assertIn("No live status", summary([], ""))

    def test_progress_and_corrupt_final_row(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "telemetry.csv"
            def row(t, updates, steps, eval_steps, evaluating):
                return (t, updates, steps, 2048, evaluating, 0.5 if evaluating else 0,
                        1 if evaluating else 0, 8, eval_steps, 180, 1,
                        evaluating, 43.0, 48.0, 0.25, 0.1)
            with source.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(FIELDS)
                writer.writerow(row(0, 0, 0, 0, 0))
                writer.writerow(row(20, 0, 200, 0, 0))
                writer.writerow(row(40, 1, 0, 0, 0))
                writer.writerow(row(50, 1, 0, 1024, 1))
                stream.write("60,1,0,bad\n")
            rows = read_rows(source)
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[-1]["evaluation_steps"], 1024)
            self.assertTrue(sparkline([0, 1, 2]))
            result = summary(rows, "https://github.com/example/actions/runs/1")
            self.assertIn("Completed PPO updates: **1**", result)
            self.assertIn("Evaluation: **active**", result)
            self.assertIn("https://github.com/example", result)
            image = root / "figure.svg"
            write_chart(rows, image)
            self.assertIn("<polyline", image.read_text(encoding="utf-8"))

    def test_evaluation_episode_causes_in_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.log"
            path.write_text(
                "[MAPPO_EVAL_EPISODE] campaign=1 case=1 blue_alive=1 "
                "terminal=timeout blue_1=alive blue_2=unknown\n"
                "[MAPPO_EVAL_EPISODE] campaign=2 case=1 blue_alive=0 "
                "terminal=leader_lost blue_1=hostile_zone "
                "blue_2=blue_collision\n"
                "[MAPPO_EVAL_EPISODE] campaign=2 case=2 blue_alive=1 "
                "terminal=timeout blue_1=alive blue_2=unknown\n"
                "[MAPPO_EVAL_EPISODE] campaign=broken case=0 "
                "blue_alive=0 terminal=unknown\n",
                encoding="utf-8",
            )
            episodes = read_eval_episodes(path)
            self.assertEqual(len(episodes), 3)
            diagnostics = "\n".join(evaluation_summary(episodes))
            self.assertIn("**#2**", diagnostics)
            self.assertIn("**2 episodes**", diagnostics)
            self.assertIn("blue_collision=1", diagnostics)
            self.assertIn("hostile_zone=1", diagnostics)
            self.assertIn("unknown=1", diagnostics)
            self.assertNotIn("**#1**", diagnostics)
            self.assertIn("No per-episode", evaluation_summary([])[0])
            self.assertIn("Blue loss sources", summary([], "", episodes))

    def test_blue_loss_transition_diagnostics_and_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "training.log"
            path.write_text(
                "[MAPPO_EVAL_LOSS] update=10 campaign=1 case=1 step=2 "
                "blue=blue_1 source=unknown speed=1 low_speed=1 fuel_empty=0\n"
                "[MAPPO_EVAL_LOSS] update=20 campaign=2 case=1 seed=42 "
                "step=7 blue=blue_2 source=unknown speed_before=30 speed=-90 "
                "accel_cmd=-1 flight_model=1 low_speed=1 fuel_empty=0 "
                "min_speed=10 low_speed_threshold=5 fuel_remaining=1999000\n"
                "[MAPPO_EVAL_LOSS] update=20 campaign=2 case=2 seed=43 "
                "step=200 blue=blue_1 source=unknown speed=50 "
                "low_speed=0 fuel_empty=1 fuel_remaining=0\n"
                "[MAPPO_EVAL_LOSS] update=20 campaign=2 case=2 seed=43 "
                "step=201 blue=blue_3 source=blue_collision speed=200 "
                "low_speed=0 fuel_empty=0\n"
                "[MAPPO_EVAL_LOSS] campaign=broken case=2 step=3 "
                "blue=blue_1 source=unknown speed=nan "
                "low_speed=1 fuel_empty=0\n",
                encoding="utf-8",
            )
            losses = read_eval_losses(path)
            self.assertEqual(len(losses), 4)
            episodes = [{"campaign": "2"}]
            diagnostics = "\n".join(evaluation_loss_summary(losses, episodes))
            self.assertIn("**3** newly destroyed", diagnostics)
            self.assertIn("low_speed=1", diagnostics)
            self.assertIn("fuel_empty=1", diagnostics)
            self.assertIn("neither=0", diagnostics)
            self.assertIn("Blue flight-model loss diagnostics",
                          summary([], "", [], losses))
            self.assertIn("No evaluation loss-transition diagnostics",
                          evaluation_loss_summary([], episodes)[0])
            output = root / "mappo-losses.csv"
            write_loss_csv(losses, output)
            with output.open(encoding="utf-8", newline="") as stream:
                result = list(csv.DictReader(stream))
            self.assertEqual(len(result), 4)
            self.assertEqual(result[1]["speed"], "-90")
            self.assertEqual(result[1]["accel_cmd"], "-1")
            self.assertEqual(result[2]["fuel_empty"], "1")

    def test_cli_prints_unicode_when_windows_console_uses_cp1252(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "training.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerow({field: 1.0 for field in FIELDS})
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "cp1252"
            command = [
                sys.executable, str(Path(__file__).with_name("mappo_metrics.py")),
                "--csv", str(csv_path), "--out", str(root / "out"),
            ]
            completed = subprocess.run(
                command, env=env, capture_output=True, encoding="utf-8",
                errors="replace", check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("▁", completed.stdout)

    def test_optimizer_diagnostics_are_finite_and_exported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "training.log"
            valid = (
                "[MAPPO_UPDATE] update=7 policy_loss=-0.12 value_loss=0.8 "
                "entropy=2.1 approx_kl=0.014 clip_fraction=0.2 "
                "explained_variance=0.45 advantage_abs_mean=1.2 "
                "actor_derivative_l1=3 critic_derivative_l1=4 "
                "log_std_gradient_l1=5 action_std_mean=0.61 learnable=20 "
                "critic_rows=24 total_ms=1450\n"
            )
            log.write_text(
                valid
                + valid.replace("update=7", "update=8").replace("0.014", "nan"),
                encoding="utf-8",
            )
            updates = read_optimizer_updates(log)
            self.assertEqual(len(updates), 1)
            self.assertEqual(updates[0]["update"], 7.0)
            self.assertEqual(updates[0]["clip_fraction"], 0.2)
            output = root / "optimizer.csv"
            write_optimizer_csv(updates, output)
            with output.open(encoding="utf-8", newline="") as stream:
                exported = list(csv.DictReader(stream))
            self.assertEqual(exported[0]["total_ms"], "1450.0")
            report = summary([], "", optimizer_updates=updates)
            self.assertIn("PPO optimizer diagnostics", report)
            self.assertIn("mappo-optimizer.csv", report)


    def test_journal_rows_follow_updates_and_campaigns(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "metrics.jsonl"
            events = [
                {"event": "start", "task": "blue_patrol"},
                {"event": "update", "update": 1, "elapsed_s": 2.0, "steps": 2048,
                 "episode_return_mean": -5.0},
                {"event": "start", "task": "blue_patrol"},  # A resumed process.
                {"event": "update", "update": 2, "elapsed_s": 3.0, "steps": 2048,
                 "episode_return_mean": -4.0},
                {"event": "evaluation", "update": 2, "suite": "validation", "episodes": 8,
                 "metrics": {"score.mean": 61.5, "mission_success.rate": 0.25}},
                {"event": "update", "update": 3, "elapsed_s": 7.0, "steps": 2048,
                 "episode_return_mean": -3.0},
                {"event": "evaluation", "update": 3, "suite": "validation", "episodes": 8,
                 "metrics": {"score.mean": 55.0, "mission_success.rate": 0.125}},
            ]
            journal.write_text("\n".join(json.dumps(e) for e in events)
                               + '\n{"event": "upd', encoding="utf-8")
            rows = read_journal_rows(journal)
            self.assertEqual([r["updates"] for r in rows], [1, 2, 2, 3, 3])
            self.assertEqual([r["elapsed_seconds"] for r in rows], [2.0, 5.0, 5.0, 9.0, 9.0])
            self.assertEqual([r["eval_completed"] for r in rows], [0, 0, 1, 1, 2])
            self.assertEqual(rows[-1]["latest_score"], 55.0)
            self.assertEqual(rows[-1]["best_score"], 61.5)
            self.assertEqual(rows[-1]["eval_success_rate"], 0.125)
            self.assertEqual(rows[2]["evaluation_cases_done"], 8.0)
            self.assertEqual(rows[3]["instant_reward"], -3.0)
            self.assertEqual(set(rows[0]), set(FIELDS))
            # The lines of the resumed runs are skipped.
            later = read_journal_rows(journal, from_line=5)
            self.assertEqual([r["updates"] for r in later], [3, 3])
            self.assertEqual(later[-1]["best_score"], 55.0)

    def test_cli_reads_a_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal = root / "metrics.jsonl"
            journal.write_text(json.dumps({"event": "update", "update": 4, "elapsed_s": 1.0,
                                           "steps": 2048}) + "\n", encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("mappo_metrics.py")),
                 "--journal", str(journal), "--out", str(root / "out")],
                capture_output=True, encoding="utf-8", errors="replace", check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("Completed PPO updates: **4**", completed.stdout)


    def test_campaigns_of_successive_processes_are_numbered_in_the_log(self):
        def episode(campaign, case):
            return (f"[MAPPO_EVAL_EPISODE] campaign={campaign} case={case} seed=1 "
                    f"steps=9 P=1 N=0 blue_alive=1 terminal=timeout blue_1=alive\n")

        def loss(campaign, case):
            return (f"[MAPPO_EVAL_LOSS] campaign={campaign} case={case} seed=1 step=3 "
                    f"blue=blue_1 source=unknown speed=1 low_speed=1 fuel_empty=0\n")
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "training.log"
            # Two block processes, each numbering its campaign 1; then a process whose
            # single-case campaigns are 1 and 2, and a loss before its case's row.
            log.write_text(
                episode(1, 1) + episode(1, 2)
                + loss(1, 1) + episode(1, 1) + episode(1, 2)
                + episode(1, 1) + episode(2, 1) + loss(2, 1), encoding="utf-8")
            episodes = read_eval_episodes(log)
            self.assertEqual([e["campaign"] for e in episodes], ["1", "1", "2", "2", "3", "4"])
            self.assertEqual([e["logged_campaign"] for e in episodes],
                             ["1", "1", "1", "1", "1", "2"])
            losses = read_eval_losses(log)
            self.assertEqual([l["campaign"] for l in losses], ["2", "5"])
            self.assertIn("**#4**, **1 episodes**", evaluation_summary(episodes)[0])


if __name__ == "__main__":
    unittest.main()
