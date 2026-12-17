"""Soft Actor-Critic for the same one-frame HoopCatch task as exp06 PPO."""
import math
import shutil
import time
from collections import deque
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tensorboardX import SummaryWriter
import wandb

from .hoop import flatten_obs
from .ppo_dcmm.models_hoop import MLP
from .ppo_dcmm.utils import RunningMeanStd


class SACActor(nn.Module):
    def __init__(self, obs_dim, act_dim, units, log_std_min=-5., log_std_max=0.):
        super().__init__()
        self.actor_mlp = MLP(units, obs_dim)
        self.mu = nn.Linear(units[-1], act_dim)
        self.log_std = nn.Linear(units[-1], act_dim)
        self.bounds = (log_std_min, log_std_max)
        for head in (self.mu, self.log_std):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)
        nn.init.constant_(self.log_std.bias, -0.5)

    def distribution(self, obs):
        h = self.actor_mlp(obs)
        mean = self.mu(h)
        log_std = self.log_std(h).clamp(*self.bounds)
        return torch.distributions.Normal(mean, log_std.exp(), validate_args=False)

    def forward(self, obs):
        dist = self.distribution(obs)
        raw = dist.rsample()
        # log(1 - tanh(raw)^2), stable even for saturated actions.
        log_det = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
        return raw.tanh(), (dist.log_prob(raw) - log_det).sum(-1, keepdim=True)

    @torch.no_grad()
    def act_inference(self, obs_dict):
        return self.mu(self.actor_mlp(obs_dict["obs"])).tanh()


class TwinQ(nn.Module):
    def __init__(self, obs_dim, act_dim, units):
        super().__init__()
        self.q1 = nn.Sequential(MLP(units, obs_dim + act_dim), nn.Linear(units[-1], 1))
        self.q2 = nn.Sequential(MLP(units, obs_dim + act_dim), nn.Linear(units[-1], 1))

    def forward(self, obs, action):
        x = torch.cat((obs, action), -1)
        return self.q1(x), self.q2(x)


class Replay:
    """Circular storage of raw observations. Apply the current RMS only on sampling."""
    def __init__(self, capacity, obs_dim, act_dim, device):
        self.widths = (obs_dim, act_dim, 1, obs_dim, 1)
        self.data = torch.empty((capacity, sum(self.widths)), device=device)
        self.size = self.pos = 0

    def add(self, batch):
        capacity = len(self.data)
        n = len(batch)
        if n > capacity:
            raise ValueError("replay_size must fit a collection")
        first = min(n, capacity - self.pos)
        self.data[self.pos:self.pos + first] = batch[:first]
        self.data[:n - first] = batch[first:]
        self.pos = (self.pos + n) % capacity
        self.size = min(capacity, self.size + n)

    def sample(self, n):
        indices = torch.randint(self.size, (n,), device=self.data.device)
        return self.data[indices].split(self.widths, dim=1)


class SAC_Hoop:
    def __init__(self, env, output_dif, full_config):
        self.env = env
        self.cfg = cfg = full_config.train.sac
        self.device = full_config.rl_device
        self.seed = int(full_config.seed)
        self.n_envs = int(full_config.num_envs)
        self.obs_dim = env.call("obs_dim")[0]
        self.act_dim = env.call("act_dim")[0]
        net = full_config.train.network
        units = list(net.mlp.units)
        self.actor = SACActor(self.obs_dim, self.act_dim, units,
                              net.log_std_min, net.log_std_max).to(self.device)
        self.q = TwinQ(self.obs_dim, self.act_dim, units).to(self.device)
        self.target = deepcopy(self.q).requires_grad_(False)
        self.rms = RunningMeanStd((self.obs_dim,)).to(self.device).eval()
        self.log_alpha = torch.tensor(math.log(cfg.initial_alpha), device=self.device, requires_grad=True)
        self.target_entropy = -float(self.act_dim)
        self.actor_lr = cfg.get("actor_learning_rate", cfg.learning_rate)
        self.actor_interval = cfg.get("actor_update_interval", 1)
        self.critic_grad_norm = cfg.get("critic_grad_norm", cfg.grad_norm)
        if type(self.actor_interval) is not int or self.actor_interval < 1:
            raise ValueError("actor_update_interval must be a positive integer")
        if not 0 < self.critic_grad_norm < math.inf:
            raise ValueError("critic_grad_norm must be positive and finite")
        self.critic_updates = 0
        self.critic_norms = []
        if cfg.get("actor_kl_limit") is not None and not (0 < cfg.actor_kl_limit < math.inf):
            raise ValueError("actor_kl_limit must be positive and finite")
        if "validation_workers" in cfg and cfg.validation_workers < 1:
            raise ValueError("validation_workers must be positive")
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=cfg.learning_rate)
        alpha_lr = cfg.get("alpha_learning_rate", cfg.learning_rate)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
        self.nn_dir = Path(output_dif) / "nn"
        self.nn_dir.mkdir(exist_ok=True, parents=True)
        self.steps = self.epoch = self.sample_credit = 0
        self.replay = None
        self.actor_start_step = 0

    @torch.no_grad()
    def update_target(self):
        for dest, src in zip(self.target.parameters(), self.q.parameters()):
            dest.lerp_(src, self.cfg.target_tau)

    def update(self, *, pause_actor=False):
        cfg = self.cfg
        obs, action, reward, nxt, done = self.replay.sample(cfg.minibatch_size)
        obs, nxt = self.rms(obs), self.rms(nxt)
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            a_next, logp_next = self.actor(nxt)
            v_next = torch.minimum(*self.target(nxt, a_next)) - alpha * logp_next
            target = reward * cfg.reward_scale_value + (1 - done) * cfg.gamma * v_next

        q1, q2 = self.q(obs, action)
        q_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.q_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        norm = nn.utils.clip_grad_norm_(self.q.parameters(), self.critic_grad_norm)
        if "critic_grad_norm" in cfg:
            self.critic_norms.append(norm.detach())
        self.q_opt.step()
        self.critic_updates += 1
        self.update_target()
        # A new critic cannot yet supply useful gradients for a pretrained policy.
        if pause_actor or (self.actor_start_step and self.steps <= self.actor_start_step):
            with torch.no_grad():
                _, logp = self.actor(obs)
            return torch.stack((q_loss.new_zeros(()), q_loss.detach(), alpha, -logp.mean()))

        self.q.requires_grad_(False)
        a, logp = self.actor(obs)
        actor_loss = (alpha * logp - torch.minimum(*self.q(obs, a))).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.grad_norm)
        self.actor_opt.step()
        self.q.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        return torch.stack((actor_loss, q_loss, alpha, -logp.mean())).detach()

    def update_block(self, batch, updates):
        """Schedule actor and temperature together. Optional KL stopping only affects this block."""
        limit = self.cfg.get("actor_kl_limit")
        warmup = bool(self.actor_start_step and self.steps <= self.actor_start_step)
        if limit is not None and not warmup:
            # Fixed observations from this collection. The common tanh preserves KL.
            with torch.no_grad():
                stride = max(1, len(batch) // 1024)
                frames = batch.reshape(-1, self.n_envs, batch.shape[-1])
                probe = self.rms(frames[::stride, :, :self.obs_dim].reshape(-1, self.obs_dim))
                old = self.actor.distribution(probe)
        losses = []
        actor_steps = 0
        kl = 0.
        paused = False
        for _ in range(updates):
            skip = paused or (self.critic_updates + 1) % self.actor_interval != 0
            losses.append(self.update(pause_actor=skip))
            if skip or warmup:
                continue
            actor_steps += 1
            if limit is not None:
                with torch.no_grad():
                    new = self.actor.distribution(probe)
                    kl = torch.distributions.kl_divergence(old, new).sum(-1).mean().item()
                if not math.isfinite(kl):
                    raise FloatingPointError(f"Nonfinite SAC policy KL at step {self.steps}")
                paused = kl >= limit
        return torch.stack(losses).sum(0), actor_steps, kl

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        x = self.rms(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        if deterministic:
            return self.actor.act_inference({"obs": x}).cpu().numpy()
        return self.actor(x)[0].cpu().numpy()

    def save(self, name, resume=False):
        state = {"algo": "SAC", "model": self.actor.state_dict(),
                 "running_mean_std": self.rms.state_dict(), "steps": self.steps}
        if resume:
            state.update(q=self.q.state_dict(), target=self.target.state_dict(),
                         actor_opt=self.actor_opt.state_dict(), q_opt=self.q_opt.state_dict(),
                         alpha_opt=self.alpha_opt.state_dict(), log_alpha=self.log_alpha.detach(),
                         epoch=self.epoch, sample_credit=self.sample_credit, actor_start_step=self.actor_start_step,
                         critic_updates=self.critic_updates,
                         replay=self.replay.data[:self.replay.size].to("cpu", copy=True),
                         pos=self.replay.pos, capacity=len(self.replay.data))
        path = self.nn_dir / name
        temp = path.with_suffix(".tmp")
        torch.save(state, temp)
        temp.replace(path)

    def restore_test(self, fn):
        state = torch.load(fn, map_location="cpu", weights_only=True)
        self.actor.load_state_dict(state["model"])
        self.rms.load_state_dict(state["running_mean_std"])
        return state

    def restore_train(self, fn):
        cfg = self.cfg
        if cfg.replay_size < max(cfg.warmup_steps, cfg.minibatch_size, cfg.horizon_length * self.n_envs):
            raise ValueError("replay_size must fit warmup, minibatch and one collection")
        self.replay = Replay(cfg.replay_size, self.obs_dim, self.act_dim, self.device)
        fine_tune = cfg.get("fine_tune", False)
        if not fn:
            if cfg.get("validation_workers") and not cfg.get("allow_fresh_start", False):
                raise ValueError("Stable SAC requires checkpoint=<full SAC replay checkpoint>")
            if fine_tune:
                raise ValueError("Fine-tuning requires checkpoint=<SAC actor or full training state>")
            return
        state = self.restore_test(fn)
        if cfg.get("validation_workers") and "replay" not in state:
            raise ValueError("SAC continuation requires a full resume.pth, including critics and replay")
        if fine_tune and "replay" not in state:
            if state.get("algo") != "SAC" or state["steps"] < cfg.warmup_steps:
                raise ValueError("Expected a pretrained SAC policy past random warmup")
            self.steps = int(state["steps"])
            self.epoch = self.steps // (cfg.horizon_length * self.n_envs)
            self.actor_start_step = self.steps + cfg.critic_warmup_steps
            # Keep the starting policy eligible for the same validation selection.
            self.save(f"ep_{self.epoch}_step_{self.steps // 1000000:04d}m_initial.pth")
            print(f"Warm start from SAC actor at {self.steps:,} steps. Rebuilding replay and Q networks. "
                  f"Actor, RMS and alpha frozen through {self.actor_start_step:,} steps.", flush=True)
            return
        if "replay" not in state or state["capacity"] != cfg.replay_size:
            raise ValueError("Resume SAC with resume.pth and the original replay_size")
        for key in ("q", "target", "actor_opt", "q_opt", "alpha_opt"):
            getattr(self, key).load_state_dict(state[key])
        self.actor_start_step = state.get("actor_start_step", 0)
        # Older checkpoints store the completed critic step count in Adam.
        q_state = next(iter(state["q_opt"]["state"].values()), {})
        self.critic_updates = int(state.get("critic_updates", q_state.get("step", 0)))
        if fine_tune or "actor_learning_rate" in cfg or "actor_update_interval" in cfg:
            # Loading Adam's state also restores the old learning rate.
            for opt, lr in ((self.actor_opt, self.actor_lr), (self.q_opt, cfg.learning_rate),
                            (self.alpha_opt, cfg.get("alpha_learning_rate", cfg.learning_rate))):
                for group in opt.param_groups:
                    group["lr"] = lr
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
        self.steps, self.epoch = state["steps"], state["epoch"]
        if cfg.get("actor_kl_limit") is not None or "actor_update_interval" in cfg:
            # The source may have used a different collection length.
            self.epoch = self.steps // (cfg.horizon_length * self.n_envs)
        self.sample_credit = state["sample_credit"]
        self.replay.add(state["replay"])
        self.replay.pos = state["pos"]

    def train(self):
        cfg = self.cfg
        if self.steps >= cfg.max_agent_steps:
            raise ValueError("max_agent_steps must exceed the checkpoint's cumulative steps")
        if cfg.max_agent_steps % self.n_envs or self.steps % self.n_envs:
            raise ValueError("max_agent_steps must be divisible by num_envs")
        selector = None
        if cfg.get("validation_workers"):
            from .sac_validation import ValidationSelector
            selector = ValidationSelector(self.nn_dir, cfg.validation_workers)
            if cfg.get("incumbent"):
                # Keep an immutable reference eligible for end-of-run selection too.
                reference = self.nn_dir / "ep_0_reference.pth"
                shutil.copyfile(cfg.incumbent, reference)
                selector.consider(reference, "incumbent")
            if self.steps:
                initial_name = f"ep_{self.epoch}_step_{self.steps // 1000000:04d}m_initial.pth"
                self.save(initial_name)
                selector.consider(self.nn_dir / initial_name, f"start_{self.steps}")
        obs = flatten_obs(self.env.reset(seed=self.seed + self.steps)[0])
        returns, lengths = np.zeros((2, self.n_envs))
        episodes = deque(maxlen=200)
        writer = SummaryWriter(str(self.nn_dir.parent / "tb"))
        print(f"SAC checkpoints: {self.nn_dir.resolve()}", flush=True)
        start, initial = time.monotonic(), self.steps
        report_every = cfg.get("report_frequency", 1)
        pending_losses = []
        report_updates = actor_updates = 0
        max_kl = 0.
        try:
            while self.steps < cfg.max_agent_steps:
                count = min(cfg.horizon_length, (cfg.max_agent_steps - self.steps) // self.n_envs)
                rollout = np.empty((count, self.n_envs, sum(self.replay.widths)), dtype=np.float32)
                for row in rollout:
                    if self.steps < cfg.warmup_steps:
                        action = np.random.uniform(-1, 1, (self.n_envs, self.act_dim)).astype(np.float32)
                    else:
                        action = self.act(obs)
                    raw, reward, term, trunc, infos = self.env.step(action)
                    nxt = flatten_obs(raw)
                    # exp06 treats timeout as a failed throw. Mask out all autoreset observations.
                    done = term | trunc
                    row[:] = np.concatenate((obs, action, reward[:, None], nxt, done[:, None]), axis=1)
                    returns += reward
                    lengths += 1
                    for i in np.flatnonzero(done):
                        episodes.append((returns[i], lengths[i], infos["final_info"][i]["success"]))
                    returns[done] = lengths[done] = 0
                    obs = nxt
                    self.steps += self.n_envs

                batch = torch.as_tensor(rollout, device=self.device).flatten(0, 1)
                self.replay.add(batch)
                if self.steps > self.actor_start_step:
                    self.rms.update(batch[:, :self.obs_dim])
                self.epoch += 1
                if self.replay.size >= max(cfg.warmup_steps, cfg.minibatch_size):
                    self.sample_credit += len(batch) * cfg.samples_per_step
                    updates, self.sample_credit = divmod(self.sample_credit, cfg.minibatch_size)
                    if updates:
                        losses, moved, kl = self.update_block(batch, updates)
                        actor_updates += moved
                        max_kl = max(max_kl, kl)
                        if not torch.isfinite(losses).all():
                            raise FloatingPointError(f"Nonfinite SAC metrics at step {self.steps}")
                        pending_losses.append(losses)
                        report_updates += updates

                # Frequent SAC updates need not write a checkpoint on every collection.
                snapshot = cfg.save_frequency > 0 and self.epoch % cfg.save_frequency == 0
                if self.epoch % report_every and not snapshot and self.steps < cfg.max_agent_steps:
                    continue
                metrics = {"sac/updates_since_report": report_updates, "sac/actor_updates": actor_updates}
                if cfg.get("actor_kl_limit") is not None:
                    metrics["sac/actor_kl"] = max_kl
                if self.critic_norms:
                    norms = torch.stack(self.critic_norms)
                    metrics["sac/critic_grad_norm"] = norms.mean().item()
                    metrics["sac/critic_clip_fraction"] = (norms > self.critic_grad_norm).float().mean().item()
                    self.critic_norms.clear()
                if report_updates:
                    means = torch.stack(pending_losses).sum(0) / report_updates
                    metrics.update(zip(("losses/actor", "losses/critic", "sac/alpha", "sac/entropy"),
                                       means.tolist()))
                    if actor_updates:
                        metrics["losses/actor"] *= report_updates / actor_updates
                    else:
                        del metrics["losses/actor"]
                    actor_updates = 0
                    max_kl = 0.
                    pending_losses.clear()
                    report_updates = 0
                if episodes:
                    for key, value in zip(("rewards", "lengths", "success"), np.mean(episodes, axis=0)):
                        metrics[f"metrics/episode_{key}_per_step"] = float(value)
                for key, value in metrics.items():
                    writer.add_scalar(key, value, self.steps)
                wandb.log(metrics, step=self.steps)
                fps = (self.steps - initial) / (time.monotonic() - start)
                phase = " (critic warmup)" if self.steps <= self.actor_start_step else ""
                extra = ""
                if "sac/actor_kl" in metrics:
                    extra = f" | Actor {metrics['sac/actor_updates']} | KL {metrics['sac/actor_kl']:.4f}"
                elif "actor_update_interval" in cfg:
                    extra = f" | Actor {metrics['sac/actor_updates']}"
                if "sac/critic_clip_fraction" in metrics:
                    extra += f" | Q clip {metrics['sac/critic_clip_fraction']:.1%}"
                print(f"SAC{phase} steps {self.steps:,} | FPS {fps:.1f} | "
                      f"Catch {metrics.get('metrics/episode_success_per_step', float('nan')):.3f} | "
                      f"Alpha {self.log_alpha.exp().item():.4f} | "
                      f"Updates {metrics['sac/updates_since_report']}{extra}", flush=True)
                self.save("last.pth")
                candidate = "last.pth"
                if snapshot:
                    candidate = f"ep_{self.epoch}_step_{self.steps // 1000000:04d}m_actor.pth"
                    self.save(candidate)
                if snapshot or self.steps == cfg.max_agent_steps:
                    self.save("resume.pth", resume=True)
                    if snapshot and cfg.get("archive_resume", False):
                        archive = self.nn_dir / f"resume_step_{self.steps}.pth"
                        temp = archive.with_suffix(".tmp")
                        shutil.copyfile(self.nn_dir / "resume.pth", temp)
                        temp.replace(archive)
                    if selector:
                        score = selector.consider(self.nn_dir / candidate, f"step_{self.steps}")
                        writer.add_scalar("validation/catch", score, self.steps)
                        writer.add_scalar("validation/best", selector.best_count / 500, self.steps)
        finally:
            writer.close()

    def test(self):
        obs = flatten_obs(self.env.reset(seed=self.seed)[0])
        results = []
        while len(results) < self.cfg.test_num_episodes:
            raw, _, term, trunc, infos = self.env.step(self.act(obs, deterministic=True))
            results.extend(infos["final_info"][i]["success"] for i in np.flatnonzero(term | trunc))
            obs = flatten_obs(raw)
        print(f"Catch rate: {np.mean(results[:self.cfg.test_num_episodes]):.3f}")
