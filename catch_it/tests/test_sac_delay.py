import unittest
from unittest.mock import patch

import pandas as pd

import eval_sac_delay as sweep
from plot_sac_delay import summarize, THROW_FIELDS


class DelaySweepTests(unittest.TestCase):
    def setUp(self):
        self.spec = dict(models={"sac": {}, "ppo": {}}, delays=[0, 7], seeds=[17, 31], step_ms=40)
        rows = []
        for name in self.spec["models"]:
            for d in self.spec["delays"]:
                for seed in self.spec["seeds"]:
                    hit = name == "ppo" or (seed == 17 and d == 0)
                    rows.append({**dict.fromkeys(THROW_FIELDS, float(seed)),
                                 "controller": name, "act_delay_steps": d, "seed": seed,
                                 "success": int(hit), "outcome": "catch" if hit else "ball_floor",
                                 "return": 100 if hit else -10, "min_ball_dist": .05, "ik_fails": 0})
        self.df = pd.DataFrame(rows)

    def test_means_are_per_controller_and_delay(self):
        table = summarize(self.df.sample(frac=1, random_state=1), self.spec)
        self.assertEqual(table.seeds.tolist(), [2] * 4)
        self.assertEqual(table.delay_ms.tolist(), [0, 280] * 2)
        self.assertEqual(table.catch_rate.tolist(), [1., 1., .5, 0.])
        self.assertAlmostEqual(table.iloc[2].ci95_low, .09453, places=4)
        self.assertAlmostEqual(table.iloc[2].ci95_high, .90547, places=4)

    def test_reject_unpaired_data(self):
        for invalid in [self.df.iloc[:-1], pd.concat([self.df.iloc[:-1], self.df.iloc[:1]]),
                        self.df.assign(seed=1), self.df.assign(launch_r=range(len(self.df))),
                        self.df.assign(success=2)]:
            with self.assertRaises(ValueError):
                summarize(invalid, self.spec)

    def test_seed_spec(self):
        self.assertEqual(sweep.seed_list("11:14"), [11, 12, 13])
        self.assertEqual(sweep.seed_list("11,14"), [11, 14])
        for invalid in ["1,1", "1:1", "-2,3", "4294967296"]:
            with self.assertRaises(ValueError):
                sweep.seed_list(invalid)

    def test_delay_buffer_and_restore(self):
        def episode(env, ctrl, seed, name):
            length, = sweep.DcmmCfg.act_delay["arm"]
            return dict(seed=seed, controller=name, act_delay_steps=length - 1)

        original = sweep.DcmmCfg.act_delay
        with patch.dict(sweep._worker, env=object(), controllers=self.spec["models"]):
            with patch.object(sweep, "run_episode", side_effect=episode):
                rows = sweep.run_seed(31)
            self.assertEqual([(r["seed"], r["controller"], r["act_delay_steps"]) for r in rows],
                             [(31, name, d) for d in range(8) for name in ("sac", "ppo")])
            self.assertIs(sweep.DcmmCfg.act_delay, original)
            with patch.object(sweep, "run_episode", return_value={"act_delay_steps": 7}):
                with self.assertRaises(RuntimeError):
                    sweep.run_seed(17)
            self.assertIs(sweep.DcmmCfg.act_delay, original)
