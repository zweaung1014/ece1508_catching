import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from omegaconf import OmegaConf

from eval_catch import RLController
from gym_dcmm.algs.hoop import flatten_obs
from gym_dcmm.algs.sac_hoop import Replay, SAC_Hoop, SACActor


class SACTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = Mock()
        self.env.call.side_effect = lambda k: [{"obs_dim": 35, "act_dim": 5}[k]]
        self.cfg = OmegaConf.create(dict(rl_device="cpu", num_envs=2, seed=1))
        self.cfg.train = OmegaConf.load("configs/train/DcmmSAC.yaml")
        self.cfg.train.network.mlp.units = [16, 8]
        self.cfg.train.sac.update(dict(replay_size=32, minibatch_size=8, warmup_steps=8, horizon_length=4))

    def agent(self):
        return SAC_Hoop(self.env, self.tmp.name, self.cfg)

    def test_replay_wrap(self):
        buf = Replay(5, 1, 1, "cpu")
        rows = torch.arange(40.).view(8, 5)
        buf.add(rows[:4])
        buf.add(rows[4:])
        self.assertEqual((buf.size, buf.pos), (5, 3))
        torch.testing.assert_close(buf.data, rows[[5, 6, 7, 3, 4]])

    def test_squash_and_log_density(self):
        actor = SACActor(35, 5, [16, 8])
        obs = torch.randn(12, 35)
        a, logp = actor(obs)
        h = actor.actor_mlp(obs)
        normal = torch.distributions.Normal(actor.mu(h), actor.log_std(h).clamp(-5., 0.).exp())
        expected = normal.log_prob(a.atanh()) - torch.log1p(-a.square())
        torch.testing.assert_close(logp, expected.sum(-1, keepdim=True), atol=2e-5, rtol=1e-5)
        with torch.no_grad():
            actor.mu.bias.fill_(100.)
        a, logp = actor(obs)
        self.assertTrue((a.abs() <= 1).all() and torch.isfinite(logp).all())

    def test_update_resume_and_evaluator(self):
        agent = self.agent()
        agent.restore_train(None)
        batch = torch.randn(24, sum(agent.replay.widths))
        batch[:, -1] = torch.arange(24) % 2
        agent.replay.add(batch)
        agent.rms.update(batch[:, :35])
        actor_before = agent.actor.mu.weight.detach().clone()
        target_before = next(agent.target.parameters()).clone()
        alpha_before = agent.log_alpha.detach().clone()
        self.assertTrue(torch.isfinite(agent.update()).all())
        self.assertFalse(torch.equal(actor_before, agent.actor.mu.weight))
        self.assertFalse(torch.equal(alpha_before, agent.log_alpha))
        expected = target_before.lerp(next(agent.q.parameters()), agent.cfg.target_tau)
        torch.testing.assert_close(next(agent.target.parameters()), expected)
        self.assertEqual(agent.rms.count.item(), 25)
        agent.steps = 24
        agent.save("resume.pth", resume=True)
        agent.save("last.pth")
        other = self.agent()
        other.restore_train(agent.nn_dir / "resume.pth")
        self.assertEqual(other.steps, 24)
        torch.manual_seed(9)
        losses = agent.update()
        torch.manual_seed(9)
        torch.testing.assert_close(other.update(), losses)
        torch.testing.assert_close(other.actor.mu.weight, agent.actor.mu.weight)
        ctrl = RLController(agent.nn_dir / "last.pth")
        agent.restore_test(agent.nn_dir / "last.pth")
        obs = {"hoop": {"pos3d": np.ones(3), "axis3d": np.zeros(3), "v_lin_3d": np.arange(3)},
               "arm": {"joint_pos": np.ones(6), "joint_vel": np.zeros(6)},
               "object": {"pos3d": np.ones(3), "v_lin_3d": np.zeros(3), "rel_pos3d": np.ones(3)},
               "prev_action": np.zeros(5)}
        np.testing.assert_allclose(ctrl.act(obs, None), agent.act(flatten_obs(obs)[None], True)[0])

    def test_fine_tune_from_actor_then_resume(self):
        src = self.agent()
        src.steps = 32
        src.rms.update(torch.randn(8, 35))
        src.save("policy.pth")
        path = src.nn_dir / "policy.pth"
        with self.assertRaisesRegex(ValueError, "resume.pth"):
            self.agent().restore_train(path)
        self.cfg.train.sac.update(dict(fine_tune=True, learning_rate=1e-4, alpha_learning_rate=1.2e-5,
                                       initial_alpha=0.00492, critic_warmup_steps=16))
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.agent().restore_train(None)
        agent = self.agent()
        agent.restore_train(path)
        self.assertEqual((agent.steps, agent.epoch, agent.actor_start_step), (32, 4, 48))
        self.assertEqual(agent.replay.size, 0)
        torch.testing.assert_close(agent.rms.running_mean, src.rms.running_mean)
        batch = torch.randn(16, sum(agent.replay.widths))
        batch[:, -1] = 0
        agent.replay.add(batch)
        agent.steps = 48
        before_q = next(agent.q.parameters()).detach().clone()
        before_alpha = agent.log_alpha.detach().clone()
        agent.update()
        self.assertFalse(torch.equal(before_q, next(agent.q.parameters())))
        torch.testing.assert_close(agent.actor.state_dict(), src.actor.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(agent.log_alpha, before_alpha, rtol=0, atol=0)
        agent.save("resume.pth", resume=True)
        self.cfg.train.sac.learning_rate = 5e-5
        self.cfg.train.sac.alpha_learning_rate = 6e-6
        resumed = self.agent()
        resumed.restore_train(agent.nn_dir / "resume.pth")
        self.assertEqual(resumed.actor_start_step, 48)
        self.assertEqual(resumed.replay.size, 16)
        self.assertEqual(resumed.q_opt.param_groups[0]["lr"], 5e-5)
        self.assertEqual(resumed.actor_opt.param_groups[0]["lr"], 5e-5)
        self.assertEqual(resumed.alpha_opt.param_groups[0]["lr"], 6e-6)
        resumed.steps += 8
        resumed.update()
        self.assertFalse(torch.equal(resumed.actor.mu.weight, src.actor.mu.weight))
        self.assertFalse(torch.equal(resumed.log_alpha, before_alpha))

    def test_replay_experiment(self):
        from hydra import compose, initialize
        with initialize(config_path="../configs"):
            cfg = compose(config_name="sac_replay")
        self.assertEqual((cfg.seed, cfg.num_envs, cfg.output_name), (1, 2, "sac_exp06_replay"))
        self.assertEqual(cfg.train.algo, "SAC")
        setup = cfg.train.sac
        collect = cfg.num_envs * setup.horizon_length
        self.assertEqual(collect * setup.save_frequency, 1024000)
        self.assertEqual(collect * setup.report_frequency, 8192)
        self.assertEqual(collect * setup.samples_per_step / setup.minibatch_size, 16)
        self.assertEqual(setup.warmup_steps, 8192)
        self.assertEqual(setup.max_agent_steps, 25000000)
        cfg.rl_device = "cpu"
        cfg.train.network.mlp.units = [16, 8]
        setup.replay_size = 16384
        setup.max_agent_steps = 16384
        agent = SAC_Hoop(self.env, self.tmp.name, cfg)
        self.assertAlmostEqual(agent.alpha_opt.param_groups[0]["lr"], 1.2e-5)
        self.assertAlmostEqual(agent.q_opt.param_groups[0]["lr"], 3e-4)
        self.assertAlmostEqual(self.agent().alpha_opt.param_groups[0]["lr"], 3e-4)
        agent.restore_train(None)
        obs = np.zeros((2, 35))
        done = np.zeros(2, dtype=bool)
        self.env.reset.return_value = obs, {}
        self.env.step.return_value = obs, np.zeros(2), done, done, {}
        agent.act = Mock(return_value=np.zeros((2, 5)))
        agent.update = Mock(return_value=torch.zeros(4))
        agent.save = Mock()
        with patch("gym_dcmm.algs.sac_hoop.flatten_obs", side_effect=lambda x: x), \
                patch("gym_dcmm.algs.sac_hoop.wandb.log") as log:
            agent.train()
        reports = [(c.kwargs["step"], c.args[0]["sac/updates_since_report"]) for c in log.call_args_list]
        self.assertEqual(reports, [(8192, 16), (16384, 512)])
        self.assertEqual(agent.update.call_count, 528)
        self.assertEqual(agent.act.call_count, 4096)
        agent.save.assert_called_with("resume.pth", resume=True)

    def test_stable_resume_and_kl_stop(self):
        from hydra import compose, initialize
        with initialize(config_path="../configs"):
            cfg = compose(config_name="sac_stable")
        c = cfg.train.sac
        self.assertEqual(c.horizon_length * cfg.num_envs, 8192)
        self.assertEqual(c.save_frequency * 8192, 1024000)
        self.assertEqual(c.samples_per_step * 8192 // c.minibatch_size, 256)
        self.assertTrue(c.archive_resume)
        agent = self.agent()
        agent.restore_train(None)
        batch = torch.randn(16, sum(agent.replay.widths))
        batch[:, -1] = 0
        agent.replay.add(batch)
        agent.steps, agent.epoch = 32, 16
        agent.update()
        agent.save("resume.pth", resume=True)
        agent.save("actor.pth")
        self.cfg.train.sac.update(dict(actor_learning_rate=c.actor_learning_rate, actor_kl_limit=1e-12,
                                       validation_workers=2, alpha_learning_rate=c.alpha_learning_rate))
        other = self.agent()
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            other.restore_train(None)
        with self.assertRaisesRegex(ValueError, "resume.pth"):
            other.restore_train(agent.nn_dir / "actor.pth")
        other.restore_train(agent.nn_dir / "resume.pth")
        self.assertEqual((other.steps, other.epoch), (32, 4))
        self.assertEqual(other.actor_opt.param_groups[0]["lr"], 3e-5)
        self.assertEqual(other.q_opt.param_groups[0]["lr"], 3e-4)
        self.assertEqual(other.alpha_opt.param_groups[0]["lr"], 1.2e-5)
        torch.testing.assert_close(other.q.state_dict(), agent.q.state_dict())
        torch.testing.assert_close(other.target.state_dict(), agent.target.state_dict())
        losses, moved, kl = other.update_block(batch, 5)
        self.assertTrue(torch.isfinite(losses).all())
        self.assertEqual(moved, 1)
        self.assertGreaterEqual(kl, other.cfg.actor_kl_limit)
        for optimizer, total in ((other.actor_opt, 2), (other.alpha_opt, 2), (other.q_opt, 6)):
            self.assertTrue(all(int(v["step"]) == total for v in optimizer.state.values()))

    def test_protect_best_validation_actor(self):
        from gym_dcmm.algs.sac_validation import ValidationSelector
        agent = self.agent()
        guard = ValidationSelector(agent.nn_dir, 1)
        with patch.object(guard, "evaluate", side_effect=[198, 120, 198, 207, ValueError("bad data")]):
            for step, expected in [(1, 1), (2, 1), (3, 1), (4, 4)]:
                agent.steps = step
                agent.save("last.pth")
                guard.consider(agent.nn_dir / "last.pth", f"step_{step}")
                self.assertEqual(agent.restore_test(guard.best)["steps"], expected)
            with self.assertRaisesRegex(ValueError, "bad data"):
                guard.consider(agent.nn_dir / "last.pth", "invalid")
            self.assertEqual(agent.restore_test(guard.best)["validation"]["successes"], 207)
        with self.assertRaises(FileExistsError):
            ValidationSelector(agent.nn_dir, 1)

    def test_validation_requires_same_seeds_and_conditions(self):
        import csv
        import json
        from gym_dcmm.algs.sac_validation import ValidationSelector
        agent = self.agent()
        guard = ValidationSelector(agent.nn_dir, 1)
        agent.save("last.pth")
        ck = (agent.nn_dir / "last.pth").resolve()
        base = ck.parent.parent / "validation"
        base.mkdir()
        meta = dict(seeds="0:500", episodes=500, checkpoint=str(ck), env_cfg={"delay": 4})
        keys = ["seed", "success", "act_delay_steps", "pos_noise_std", "vel_noise_std",
                "pid_gain_mean", "launch_r", "launch_az_deg", "target_r", "target_az_deg", "target_z"]
        def results(n):
            (base / "rl_trial.json").write_text(json.dumps(meta), encoding="utf-8")
            with (base / "rl_trial.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(keys)
                writer.writerows([i, i % 2] + [0] * (len(keys) - 2) for i in range(n))
        with patch("gym_dcmm.algs.sac_validation.subprocess.run"):
            results(499)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                guard.consider(ck, "trial")
            self.assertFalse(guard.best.exists())
            results(500)
            self.assertEqual(guard.consider(ck, "trial"), 0.5)
            meta["env_cfg"]["delay"] = 2
            results(500)
            with self.assertRaisesRegex(ValueError, "conditions changed"):
                guard.consider(ck, "trial")

    def test_stable_selection_covers_initial_periodic_and_final(self):
        from gym_dcmm.algs.sac_validation import ValidationSelector
        source = self.agent()
        source.restore_train(None)
        source.steps = 32
        source.replay.add(torch.zeros((16, sum(source.replay.widths))))
        source.save("resume.pth", resume=True)
        source.save("reference.pth")
        cfg = self.cfg.train.sac
        cfg.update(dict(validation_workers=1, incumbent=str(source.nn_dir / "reference.pth"),
                        actor_learning_rate=3e-5, actor_kl_limit=0.02,
                        save_frequency=2, archive_resume=True, max_agent_steps=56))
        agent = self.agent()
        agent.restore_train(source.nn_dir / "resume.pth")
        obs = np.zeros((2, 35))
        done = np.zeros(2, dtype=bool)
        self.env.reset.return_value = obs, {}
        self.env.step.return_value = obs, np.zeros(2), done, done, {}
        with patch("gym_dcmm.algs.sac_hoop.flatten_obs", side_effect=lambda x: x), \
                patch("gym_dcmm.algs.sac_hoop.wandb.log"), \
                patch.object(ValidationSelector, "evaluate", side_effect=[198, 179, 201, 180]) as score:
            agent.train()
        self.assertEqual([c.args[1] for c in score.call_args_list],
                         ["incumbent", "start_32", "step_48", "step_56"])
        self.assertEqual(score.call_args_list[2].args[0].name, "ep_6_step_0000m_actor.pth")
        self.assertTrue((agent.nn_dir / "resume_step_48.pth").exists())
        self.assertEqual(agent.restore_test(agent.nn_dir / "best_validation.pth")["steps"], 48)
        self.assertEqual(agent.restore_test(agent.nn_dir / "last.pth")["steps"], 56)

    def test_replay_q2_fresh_schedule_and_validation(self):
        from hydra import compose, initialize
        from gym_dcmm.algs.sac_validation import ValidationSelector
        with initialize(config_path="../configs"):
            cfg = compose(config_name="sac_replay_q2")
        opt = cfg.train.sac
        self.assertEqual(cfg.checkpoint, "")
        self.assertEqual((cfg.seed, cfg.train.algo), (1, "SAC"))
        self.assertNotIn("incumbent", opt)
        self.assertNotIn("actor_kl_limit", opt)
        steps = opt.horizon_length * cfg.num_envs
        self.assertEqual(steps, 256)
        self.assertEqual(steps * opt.report_frequency, 8192)
        self.assertEqual(steps * opt.save_frequency, 204800)
        self.assertEqual(steps * opt.samples_per_step // opt.minibatch_size, 32)
        self.assertEqual((opt.warmup_steps, opt.initial_alpha), (8192, 0.1))
        self.assertEqual((opt.grad_norm, opt.critic_grad_norm), (1., 16.))
        self.assertEqual((opt.actor_update_interval, opt.alpha_learning_rate), (2, 4.8e-5))
        cfg.rl_device = "cpu"
        cfg.train.network.mlp.units = [16, 8]
        opt.replay_size = 16384
        opt.max_agent_steps = 8192
        agent = SAC_Hoop(self.env, self.tmp.name, cfg)
        agent.restore_train(None)
        self.assertEqual((agent.steps, agent.critic_updates, agent.replay.size), (0, 0, 0))
        obs = np.zeros((cfg.num_envs, 35))
        done = np.zeros(cfg.num_envs, dtype=bool)
        self.env.reset.return_value = obs, {}
        self.env.step.return_value = obs, np.ones(cfg.num_envs), done, done, {}
        with patch("gym_dcmm.algs.sac_hoop.flatten_obs", side_effect=lambda x: x), \
                patch("gym_dcmm.algs.sac_hoop.wandb.log") as log, \
                patch.object(ValidationSelector, "evaluate", return_value=50) as evaluate:
            agent.train()
        evaluate.assert_called_once()
        self.assertEqual(evaluate.call_args.args[1], "step_8192")
        metrics = log.call_args.args[0]
        self.assertEqual((metrics["sac/updates_since_report"], metrics["sac/actor_updates"]), (32, 16))
        self.assertLessEqual(0., metrics["sac/critic_clip_fraction"])
        self.assertLessEqual(metrics["sac/critic_clip_fraction"], 1.)
        self.assertGreater(metrics["sac/critic_grad_norm"], 0.)
        self.assertFalse(agent.critic_norms)
        self.assertEqual(agent.restore_test(agent.nn_dir / "best_validation.pth")["steps"], 8192)

    def test_actor_schedule_across_partial_batches_and_old_resumes(self):
        self.cfg.train.sac.update(dict(actor_update_interval=2, critic_grad_norm=16.))
        agent = self.agent()
        agent.restore_train(None)
        batch = torch.randn(16, sum(agent.replay.widths))
        batch[:, -1] = 0
        agent.replay.add(batch)
        agent.steps = 16
        self.assertEqual(agent.update_block(batch, 3)[1], 1)
        self.assertEqual(agent.critic_updates, 3)
        agent.save("resume.pth", resume=True)
        state = torch.load(agent.nn_dir / "resume.pth", map_location="cpu", weights_only=True)
        state.pop("critic_updates")
        torch.save(state, agent.nn_dir / "old.pth")
        for name in ("resume.pth", "old.pth"):
            other = self.agent()
            other.restore_train(agent.nn_dir / name)
            self.assertEqual(other.critic_updates, 3)
            self.assertEqual(other.update_block(batch, 1)[1], 1)
            for opt, n in ((other.q_opt, 4), (other.actor_opt, 2), (other.alpha_opt, 2)):
                self.assertTrue(all(int(s["step"]) == n for s in opt.state.values()))

    def test_reject_invalid_update_interval_and_norm(self):
        for interval in (0, -1, 1.5):
            self.cfg.train.sac.actor_update_interval = interval
            with self.assertRaisesRegex(ValueError, "actor_update_interval"):
                self.agent()
        self.cfg.train.sac.actor_update_interval = 2
        self.cfg.train.sac.critic_grad_norm = 0
        with self.assertRaisesRegex(ValueError, "critic_grad_norm"):
            self.agent()

    def test_exp06_settings(self):
        sac = OmegaConf.load("configs/train/DcmmSAC.yaml")
        ppo = OmegaConf.load("configs/train/DcmmPPO.yaml")
        self.assertEqual(sac.network.mlp.units, ppo.network.mlp.units)
        for key in ("gamma", "learning_rate", "reward_scale_value", "grad_norm", "horizon_length",
                    "minibatch_size", "max_agent_steps", "save_frequency"):
            self.assertEqual(sac.sac[key], ppo.ppo[key], key)
        self.assertEqual(sac.sac.samples_per_step, ppo.ppo.mini_epochs)


if __name__ == "__main__":
    unittest.main()
