"""无需 GPU 或训练依赖的排队工具回归测试。"""

from pathlib import Path
import socket
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import uuid

from tools import wait_for_gpu as queue


class WaitForGPUTest(unittest.TestCase):
    def setUp(self):
        self.uuid = f"GPU-{uuid.uuid4()}"
        self.args = queue.parse_args(["--gpu", "0", "--min-free-gib", "60", "--", "echo", "a b", "$HOME"])
        self.probe = self.mock("sample")
        self.sleep = self.mock("time.sleep")
        self.run_cmd = self.mock("subprocess.run")
        self.run_cmd.return_value.returncode = 0

    def mock(self, name):
        context = patch("tools.wait_for_gpu." + name)
        self.addCleanup(context.stop)
        return context.start()

    def samples(self, *free):
        self.probe.side_effect = [(self.uuid, 81920, value) for value in free]

    def test_streak_reset_final_recheck_and_failure(self):
        self.samples(61440, 61439, 62000, 62000, 62000, 61000, 61440, 61440, 61440, 61440)
        self.run_cmd.return_value.returncode = 7
        self.assertEqual(queue.wait_and_run(self.args), 7)
        self.assertEqual(self.probe.call_count, 10)
        self.assertEqual(self.sleep.call_count, 7)
        self.run_cmd.assert_called_once()
        self.assertEqual(self.run_cmd.call_args.args[0], ["echo", "a b", "$HOME"])
        self.assertEqual(self.run_cmd.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], self.uuid)

    def test_cancel_during_last_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.args.cancel_file = Path(tmp) / "cancel"
            self.args.checks = 1

            def probe(gpu):
                if self.probe.call_count == 2:
                    self.args.cancel_file.touch()
                return self.uuid, 81920, 64000

            self.probe.side_effect = probe
            self.assertEqual(queue.wait_and_run(self.args), 130)
            self.run_cmd.assert_not_called()

    def test_lost_mount(self):
        self.args.mount = ["/mnt", "storage:/data"]
        self.samples(72000, 72000, 72000)
        with patch("subprocess.check_output", side_effect=["storage:/data\n", "/dev/root\n"]):
            with self.assertRaises(RuntimeError):
                queue.wait_and_run(self.args)
        self.run_cmd.assert_not_called()

    def test_failed_probe(self):
        self.probe.side_effect = subprocess.TimeoutExpired("nvidia-smi", 15)
        with self.assertRaises(subprocess.TimeoutExpired):
            queue.wait_and_run(self.args)
        self.run_cmd.assert_not_called()

    def test_busy_lock_then_release(self):
        self.args.checks = 1
        self.samples(64000, 64000, 64000)
        with socket.socket(socket.AF_UNIX) as other:
            self.assertTrue(queue.try_lock(other, self.uuid))
            self.sleep.side_effect = lambda seconds: other.close()
            self.assertEqual(queue.wait_and_run(self.args), 0)
        self.sleep.assert_called_once_with(30)
        self.run_cmd.assert_called_once()

    def test_uuid_change(self):
        self.args.checks = 1
        self.probe.side_effect = [(self.uuid, 81920, 64000), ("GPU-other", 81920, 64000)]
        with self.assertRaises(RuntimeError):
            queue.wait_and_run(self.args)
        self.run_cmd.assert_not_called()

    def test_impossible_threshold(self):
        self.samples(72000)
        self.args.min_free_gib = 81
        with self.assertRaises(RuntimeError):
            queue.wait_and_run(self.args)
        self.run_cmd.assert_not_called()
