import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import signal
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import launch


GPU0 = "GPU-4ac4b341-3045-1093-fec3-492516863e5a"
GPU1 = "GPU-2a59fb49-6bef-5320-74ab-ffb24d056908"


class AdmissionTest(unittest.TestCase):
    def observe(self, workers, apps, reserve=1280, used=1000, host=.20):
        devices = [["0", GPU0, "RTX 3090", str(used), "24576", "350", "350"],
                   ["1", GPU1, "RTX 3090", "230", "24576", "N/A", "350"]]
        with (patch.object(launch, "host_ram_fraction", return_value=host),
              patch.object(launch, "workers", return_value=workers),
              patch.object(launch, "query", side_effect=[devices, apps])):
            return launch.sample(Path("/tmp/stage"), 24135, reserve)

    def test_only_session_load_controls_eighty_five_percent_and_process_count(self):
        workers = {pid: (GPU0, 1280) for pid in range(1, 6)}
        apps = [[GPU0, str(pid), "600"] for pid in workers]
        apps.append([GPU0, "100", "18400"])
        result = self.observe(workers, apps, used=21500)
        card = result["cards"][0]
        self.assertEqual(card["session_sum_mib"], 3000)
        self.assertEqual(card["session_process_count"], 5)
        self.assertEqual(card["watts"], 350)
        self.assertFalse(card["admit"])
        self.assertTrue(result["cards"][1]["admit"])
        apps[-1][2] = "16300"
        self.assertTrue(self.observe(workers, apps, used=19400)["cards"][0]["admit"])
        self.assertTrue(self.observe({}, [], used=21500)["cards"][0]["admit"])

    def test_count_pending_reservations_on_their_card(self):
        workers = {10: (GPU0, 4000), 20: (GPU0, 1500), 30: (GPU1, 3000)}
        apps = [[GPU0, "10", "3600"]]
        selected, _ = self.observe(workers, apps, reserve=2500, used=3600)["cards"]
        self.assertEqual(selected["pending_pids"], [20])
        self.assertEqual(selected["session_unallocated_mib"], 1900)
        self.assertEqual(selected["session_projected_mib"], 8000)
        self.assertTrue(selected["admit"])
        selected, other = self.observe(workers, apps, reserve=3000, used=3600)["cards"]
        self.assertFalse(selected["admit"])
        self.assertTrue(other["admit"])

    def test_current_session_threshold_unknown_residency_and_ram(self):
        workers = {10: (GPU0, 7000)}
        current = self.observe(workers, [[GPU0, "10", "6963"]], reserve=1000)["cards"][0]
        self.assertTrue(current["admit"])
        over = self.observe(workers, [[GPU0, "10", "6964"]], reserve=1000)["cards"][0]
        self.assertFalse(over["admit"])
        unavailable = self.observe(workers, [[GPU0, "10", "N/A"]], reserve=1000)["cards"]
        self.assertFalse(unavailable[0]["admit"])
        self.assertTrue(unavailable[1]["admit"])
        result = self.observe({}, [], host=.90)
        self.assertTrue(result["alarm"])
        self.assertTrue(all(not card["admit"] for card in result["cards"]))

    def test_reservation_breach_pauses_admission_and_detects_session_risk(self):
        apps = [[GPU0, "10", "4500"]]
        breach = self.observe({10: (GPU0, 4000)}, apps, used=23000)["cards"][0]
        self.assertEqual(breach["over_reservation_pids"], [10])
        self.assertFalse(breach["admit"])
        self.assertFalse(breach["capacity_risk"])
        at_risk = self.observe({10: (GPU0, 4000), 20: (GPU0, 4000)}, apps)["cards"][0]
        self.assertTrue(at_risk["capacity_risk"])
        self.assertEqual(at_risk["session_committed_mib"], 8500)


class LaunchTest(unittest.TestCase):
    def test_plan_pins_paths_devices_and_memory_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(stage=Path(tmp), usable_mib=24135, allocator_mib=None,
                                      reserve_mib=None, model="MGOE", dataset="kuairand",
                                      seed=2022, gpu=GPU1)
            _, command = launch.plan(args)
            argv = command["argv"]
            self.assertEqual(command["cwd"], str(launch.ENTRY.parent))
            self.assertEqual(command["env"]["CUDA_VISIBLE_DEVICES"], GPU1)
            self.assertEqual(command["reserve_mib"], 2048)
            self.assertIn("set_per_process_memory_fraction", argv[4])
            expected = {"--model": "MGOE", "--dataset": "kuairand", "--seed": "2022",
                        "--data": str(launch.DATA["kuairand"]), "--device": "cuda:0",
                        "--graph-source": str(launch.GRAPH), "--config": str(launch.CONFIG),
                        "--cache-dir": f"{tmp}/cache", "--output": f"{tmp}/raw", "--threads": "2"}
            self.assertEqual(dict(zip(argv[8::2], argv[9::2], strict=True)), expected)
            args.model = "MMFI"
            _, command = launch.plan(args)
            self.assertEqual(command["allocator_mib"], 2304)
            self.assertEqual(command["reserve_mib"], 3328)
            self.assertNotIn("--graph-source", command["argv"])
            args.reserve_mib = 3000
            with self.assertRaisesRegex(ValueError, "cover the allocator"):
                launch.plan(args)

    def test_records_launch_and_propagates_mock_worker_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            examples = stage / "examples"
            child = unittest.mock.Mock(pid=10001, returncode=9)
            child.poll.return_value = 9
            sample = dict(alarm=False, cards=[dict(uuid=GPU0, admit=True, session_pids_mib={})])
            allocated = dict(alarm=False, cards=[dict(uuid=GPU0, admit=True,
                                                     capacity_risk=False, over_reservation_pids=[10001],
                                                     session_pids_mib={10001: 600})])
            normal = dict(alarm=False, cards=[dict(uuid=GPU0, admit=True,
                                                  capacity_risk=False, over_reservation_pids=[],
                                                  session_pids_mib={10001: 600})])
            child.wait.side_effect = [subprocess.TimeoutExpired("mock worker", 2),
                                      subprocess.TimeoutExpired("mock worker", 2), 9]
            source = dict(source_sha256="old-source", sha256="recheck-source")
            with (patch.object(launch, "EXAMPLES", examples),
                  patch.object(launch, "runtime_receipt", return_value=(launch.EXPECTED_RUNTIME, source)),
                  patch.object(launch, "sample", side_effect=[sample, allocated, normal]),
                  patch.object(launch.subprocess, "Popen", return_value=child) as popen,
                  patch.object(launch, "git", return_value=b"test-head"),
                  redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
                status = launch.main(["run", "--stage", tmp, "--gpu", GPU0, "--model", "MMFI",
                                      "--dataset", "kuairand", "--seed", "2022"])
            self.assertEqual(status, 9)
            self.assertEqual(popen.call_args.kwargs["cwd"], examples)
            self.assertEqual(child.wait.call_args_list, [unittest.mock.call(timeout=2),
                                                         unittest.mock.call(timeout=2),
                                                         unittest.mock.call(timeout=15)])
            for required in [examples / "output", examples / "model_para", stage / "raw", stage / "cache"]:
                self.assertTrue(required.is_dir())
            receipts = stage / "resources"
            start, end = map(json.loads, (receipts / "launches.jsonl").read_text().splitlines())
            self.assertEqual((start["event"], end["event"], end["returncode"]), ("launch", "exit", 9))
            self.assertEqual(start["source_commit"], "test-head")
            self.assertEqual(start["recheck_source"], source)
            events = [json.loads(row)["event"] for row in (receipts / "samples.jsonl").read_text().splitlines()]
            self.assertEqual(events, ["admission", "running", "running"])

    def test_protects_existing_test_authorization(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Complete seed 2022"):
                launch.confirm_seed(directory, 2023)
            attempt = directory / "seed_2022_attempts/run_unit"
            attempt.mkdir(parents=True)
            (attempt / "TEST_AUTHORIZED.json").touch()
            with self.assertRaisesRegex(ValueError, "Test authorization"):
                launch.confirm_seed(directory, 2022)

    def test_capacity_stop_selects_only_the_own_newest_pretest_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            resources = stage / "resources"
            resources.mkdir()
            samples = resources / "samples.jsonl"
            ledger = resources / "launches.jsonl"
            for seed, pid in [(2022, 10001), (2023, 10002), (2024, 10003)]:
                launch.append(ledger, dict(event="launch", seed=seed, pid=pid, model="MMFI", dataset="kuairand"))
            args = argparse.Namespace(stage=stage, usable_mib=24135, gpu=GPU0,
                                      model="MMFI", dataset="kuairand", seed=2023)
            authorized = stage / "raw/MMFI/kuairand/seed_2024_attempts/run_unit"
            authorized.mkdir(parents=True)
            (authorized / "TEST_AUTHORIZED.json").touch()
            observed = dict(cards=[dict(uuid=GPU0, capacity_risk=True,
                                       session_reservations_mib={10001: 3328, 10002: 3328, 10003: 1536})])
            with (patch.object(launch, "sample", return_value=observed),
                  patch.object(launch, "stop_pretest", return_value=-signal.SIGKILL) as stop):
                self.assertIsNone(launch.stop_at_risk(SimpleNamespace(pid=10001), args, 3328, samples))
                self.assertIsNone(launch.stop_at_risk(SimpleNamespace(pid=10003), args, 3328, samples))
                self.assertFalse(stop.called)
                child = SimpleNamespace(pid=10002)
                self.assertEqual(launch.stop_at_risk(child, args, 3328, samples), -signal.SIGKILL)
                stop.assert_called_once_with(child, stage / "raw/MMFI/kuairand", 2023)
                self.assertEqual(json.loads(samples.read_text())["event"], "reservation_stop")

    def test_stopped_child_is_killed_only_after_authorization_recheck(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            authorized = directory / "seed_2022_attempts/run_unit"
            authorized.mkdir(parents=True)
            with patch.object(launch.os, "waitid", return_value=SimpleNamespace(si_code=launch.os.CLD_STOPPED)):
                child = unittest.mock.Mock(pid=10001)
                child.poll.return_value = -signal.SIGKILL
                child.wait.return_value = -signal.SIGKILL
                self.assertEqual(launch.stop_pretest(child, directory, 2022), -signal.SIGKILL)
                child.send_signal.assert_called_once_with(signal.SIGSTOP)
                child.kill.assert_called_once()

                (authorized / "TEST_AUTHORIZED.json").touch()
                child = unittest.mock.Mock(pid=10002)
                child.poll.return_value = None
                self.assertIsNone(launch.stop_pretest(child, directory, 2022))
                self.assertEqual(child.send_signal.call_args_list,
                                 [unittest.mock.call(signal.SIGSTOP), unittest.mock.call(signal.SIGCONT)])
                self.assertFalse(child.kill.called)


if __name__ == "__main__":
    unittest.main()
