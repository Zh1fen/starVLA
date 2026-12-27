"""用合成观测检查 RMBench 接口。无需真实模型、资产或 GPU。"""

import unittest
from unittest.mock import Mock

import numpy as np

from examples.simBenchmarks.RMBench.eval_files.model2rmbench_interface import RMBenchPolicy


class TestRMBenchPolicy(unittest.TestCase):
    def setUp(self):
        self.server = Mock()
        self.server.get_server_metadata.return_value = {
            "policy": "lingbot-vla-v2-robotwin",
            "chunk_size": 2,
            "cameras": ["head", "left", "right"],
        }
        self.actions = np.arange(28, dtype=np.float32).reshape(2, 14)
        self.server.predict_action.return_value = {"ok": True, "data": {"actions": self.actions}}
        self.client = RMBenchPolicy(self.server)
        self.obs = {
            "vision": {
                name: {"color": np.full((2, 2, 3), [i, 8, 9], np.uint8)}
                for i, name in enumerate(("cam_head", "cam_left_wrist", "cam_right_wrist"))
            },
            "state": dict(
                left_arm_joint_state=np.arange(6),
                left_ee_joint_state=[6],
                right_arm_joint_state=np.arange(7, 13),
                right_ee_joint_state=[13],
            ),
            "instruction": "put back",
        }

    def test_request_and_reset(self):
        for seed in (100000, 100001):
            self.client.call("prepare_case", {"seed": seed, "instruction": "put back"})
            self.client.call("reset")
            for first in (True, False):
                self.client.call("update_obs", self.obs)
                np.testing.assert_array_equal(self.client.call("get_action"), self.actions)
                query = self.server.predict_action.call_args.args[0]
                self.assertEqual(query["reset"], first)
                (sample,) = query["examples"]
                self.assertEqual(sample["lang"], "put back")
                np.testing.assert_array_equal(sample["state"], np.arange(14))
                self.assertEqual([x[0, 0].tolist() for x in sample["image"]], [[0, 8, 9], [1, 8, 9], [2, 8, 9]])
            self.client.call("trial_end", {"seed": seed, "success": False})
        self.assertEqual([t["seed"] for t in self.client.trials], [100000, 100001])

    def test_reject_invalid_action(self):
        for actions in (self.actions[:, :-1], self.actions[:1], self.actions * np.nan):
            self.server.predict_action.return_value["data"]["actions"] = actions
            with self.assertRaises(ValueError):
                self.client.run_policy(self.obs, "put back")

    def test_reject_bad_state(self):
        self.obs["state"]["left_arm_joint_state"] = np.zeros(7)
        with self.assertRaises(ValueError):
            self.client.run_policy(self.obs, "put back")
        self.server.predict_action.assert_not_called()


if __name__ == "__main__":
    unittest.main()
