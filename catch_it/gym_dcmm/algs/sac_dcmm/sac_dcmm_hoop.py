"""Soft Actor-Critic for the hoop-catching task: a drop-in alternative to PPO_Hoop (same train/test interface).

Squashed-Gaussian actor, twin Q networks with Polyak targets, automatic entropy tuning, a GPU replay buffer.
Same 35-number observation (running mean/std normalized), same actions in [-1, 1], same episode statistics.
Needs the gymnasium 1.0 vector env's same-step autoreset (infos["final_obs"]), as the PPO code does for final_info.
"""
import os
import time
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from tensorboardX import SummaryWriter

from ..ppo_dcmm.utils import AverageScalarMeter, RunningMeanStd
from ..ppo_dcmm.ppo_dcmm_hoop import OUTCOME_NAMES, EPISODE_STATS


def mlp(inp, units, out):
    layers = []
    for u in units:
        layers += [nn.Linear(inp, u), nn.ELU()]
        inp = u
    layers.append(nn.Linear(inp, out))
    return nn.Sequential(*layers)


class SACActor(nn.Module):
    def __init__(self, obs_dim, act_dim, units, log_std_min, log_std_max):
        super().__init__()
        self.net = mlp(obs_dim, units, 2 * act_dim)
        self.log_std_min, self.log_std_max = log_std_min, log_std_max

    def forward(self, obs, deterministic=False):
        mu, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = torch.tanh(log_std)
        log_std = self.log_std_min + 0.5 * (log_std + 1) * (self.log_std_max - self.log_std_min)
        if deterministic:
            return torch.tanh(mu), None
        dist = torch.distributions.Normal(mu, log_std.exp())
        u = dist.rsample()
        a = torch.tanh(u)
        # log-prob with the tanh change of variables (numerically stable form)
        logp = dist.log_prob(u).sum(-1) - (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return a, logp


class SACCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, units):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, units, 1)
        self.q2 = mlp(obs_dim + act_dim, units, 1)

    def forward(self, obs, act):
        x = torch.cat([obs, act], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class ReplayBuffer:
    def __init__(self, size, obs_dim, act_dim, device):
        self.size, self.ptr, self.full, self.device = size, 0, False, device
        self.obs = torch.zeros((size, obs_dim), device=device)
        self.next_obs = torch.zeros((size, obs_dim), device=device)
        self.act = torch.zeros((size, act_dim), device=device)
        self.rew = torch.zeros(size, device=device)
        self.term = torch.zeros(size, device=device)

    def __len__(self):
        return self.size if self.full else self.ptr

    def add(self, obs, act, rew, next_obs, term):
        n = obs.shape[0]
        idx = (torch.arange(n, device=self.device) + self.ptr) % self.size
        self.obs[idx], self.act[idx], self.rew[idx] = obs, act, rew
        self.next_obs[idx], self.term[idx] = next_obs, term
        self.full = self.full or self.ptr + n >= self.size
        self.ptr = (self.ptr + n) % self.size

    def sample(self, batch):
        i = torch.randint(0, len(self), (batch,), device=self.device)
        return self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.term[i]


class SAC_Hoop(object):
    def __init__(self, env, output_dif, full_config):
        self.device = full_config['rl_device']
        self.seed = int(full_config.seed)
        net = full_config.train.network
        cfg = self.cfg = full_config.train.sac
        self.env = env
        self.num_actors = int(cfg['num_actors'])
        self.act_dim = self.env.call("act_dim")[0]
        self.obs_dim = self.env.call("obs_dim")[0]
        units = list(net.mlp.units)

        self.actor = SACActor(self.obs_dim, self.act_dim, units, net.log_std_min, net.log_std_max).to(self.device)
        self.critic = SACCritic(self.obs_dim, self.act_dim, units).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)
        self.log_alpha = torch.tensor(np.log(float(cfg['init_alpha'])), device=self.device, requires_grad=True)
        te = cfg['target_entropy']
        self.target_entropy = -float(self.act_dim) if te == 'auto' else float(te)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), float(cfg['actor_lr']))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), float(cfg['critic_lr']))
        self.alpha_opt = torch.optim.Adam([self.log_alpha], float(cfg['alpha_lr']))

        self.normalize_input = cfg['normalize_input']
        self.running_mean_std = RunningMeanStd((self.obs_dim,)).to(self.device)
        self.gamma, self.tau = float(cfg['gamma']), float(cfg['tau'])
        self.reward_scale = float(cfg['reward_scale_value'])
        self.batch_size = int(cfg['batch_size'])
        self.horizon_length = int(cfg['horizon_length'])
        self.rollout_size = self.horizon_length * self.num_actors
        self.updates_per_epoch = max(1, int(round(self.rollout_size * float(cfg['updates_per_step']))))
        self.learning_starts = int(cfg['learning_starts'])
        self.grad_norm = float(cfg['grad_norm'])
        self.save_freq = cfg['save_frequency']
        self.max_agent_steps = cfg['max_agent_steps']
        self.max_test_steps = cfg['max_test_steps']
        self.buffer = ReplayBuffer(int(cfg['buffer_size']), self.obs_dim, self.act_dim, self.device)

        self.output_dir = output_dif
        self.nn_dir = os.path.join(output_dif, 'nn')
        os.makedirs(self.nn_dir, exist_ok=True)
        self.writer = SummaryWriter(os.path.join(output_dif, 'tb'))

        keys = EPISODE_STATS + ['outcome/' + n for n in OUTCOME_NAMES[1:]]
        self.episode_rewards = AverageScalarMeter(200)
        self.episode_lengths = AverageScalarMeter(200)
        self.episode_stats = {k: AverageScalarMeter(200) for k in keys}
        n_test = cfg['test_num_episodes']
        self.episode_test_rewards = AverageScalarMeter(n_test)
        self.episode_test_lengths = AverageScalarMeter(n_test)
        self.episode_test_stats = {k: AverageScalarMeter(n_test) for k in keys}

        self.current_rewards = torch.zeros((self.num_actors, 1), device=self.device)
        self.current_lengths = torch.zeros(self.num_actors, device=self.device)
        self.obs = None
        self.epoch_num = 0
        self.agent_steps = 0
        self.best_rewards = -10000
        self.extra_info = {}

    # ---- observation handling (same 35-number order as PPO_Hoop.obs2tensor) ----
    @staticmethod
    def _frame(o):
        return np.concatenate((o["hoop"]["pos3d"], o["hoop"]["axis3d"], o["hoop"]["v_lin_3d"],
                               o["arm"]["joint_pos"], o["arm"]["joint_vel"],
                               o["object"]["pos3d"], o["object"]["v_lin_3d"], o["object"]["rel_pos3d"],
                               o["prev_action"]), axis=-1)

    def obs2tensor(self, obs):
        return torch.tensor(self._frame(obs), dtype=torch.float32, device=self.device)

    def norm(self, x):
        return self.running_mean_std(x) if self.normalize_input else x

    def update_episode_stats(self, infos, meters):
        if "final_info" not in infos:
            return
        for i in np.nonzero(infos["_final_info"])[0]:
            fi = infos["final_info"][i]
            for k in EPISODE_STATS:
                meters[k].update(torch.tensor([float(fi[k])]))
            for oid, name in enumerate(OUTCOME_NAMES[1:], start=1):
                meters['outcome/' + name].update(torch.tensor([float(fi["outcome"] == oid)]))

    # ---- acting ----
    @torch.no_grad()
    def act(self, obs, deterministic=False):
        a, _ = self.actor(self.norm(obs), deterministic)
        return a

    def step_env(self, actions, store):
        obs, r, term, trunc, infos = self.env.step(torch.clamp(actions, -1, 1).cpu().numpy())
        new_obs = self.obs2tensor(obs)
        next_obs = new_obs.clone()
        done = torch.tensor(term | trunc, device=self.device)
        # on a finished env, `obs` is already the next episode's first obs: the true next obs is in final_obs
        if "final_obs" in infos:
            for i in np.nonzero(infos["_final_obs"])[0]:
                next_obs[i] = torch.tensor(self._frame(infos["final_obs"][i]), dtype=torch.float32, device=self.device)
        rewards = torch.tensor(r, dtype=torch.float32, device=self.device)
        if store is not None:
            # only true termination cuts the bootstrap; a time-limit truncation does not
            self.buffer.add(self.obs, actions, self.reward_scale * rewards, next_obs,
                            torch.tensor(term, dtype=torch.float32, device=self.device))
        self.obs = new_obs
        self.current_rewards += rewards.unsqueeze(1)
        self.current_lengths += 1
        idx = done.nonzero(as_tuple=False)
        rew_m, len_m, stats = ((self.episode_rewards, self.episode_lengths, self.episode_stats) if store is not None
                               else (self.episode_test_rewards, self.episode_test_lengths, self.episode_test_stats))
        rew_m.update(self.current_rewards[idx])
        len_m.update(self.current_lengths[idx])
        self.update_episode_stats(infos, stats)
        nd = 1.0 - done.float()
        self.current_rewards *= nd.unsqueeze(1)
        self.current_lengths *= nd

    # ---- learning ----
    def update(self):
        obs, act, rew, next_obs, term = self.buffer.sample(self.batch_size)
        obs, next_obs = self.norm(obs), self.norm(next_obs)
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            na, nlogp = self.actor(next_obs)
            tq1, tq2 = self.critic_target(next_obs, na)
            target = rew + self.gamma * (1 - term) * (torch.min(tq1, tq2) - alpha * nlogp)
        q1, q2 = self.critic(obs, act)
        c_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad()
        c_loss.backward()
        if self.grad_norm > 0:
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_norm)
        self.critic_opt.step()

        a, logp = self.actor(obs)
        q1p, q2p = self.critic(obs, a)
        a_loss = (alpha * logp - torch.min(q1p, q2p)).mean()
        self.actor_opt.zero_grad()
        a_loss.backward()
        if self.grad_norm > 0:
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_norm)
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                tp.mul_(1 - self.tau).add_(self.tau * p)
        return c_loss.detach(), a_loss.detach(), alpha.detach(), -logp.detach().mean()

    def train(self):
        start = time.time()
        reset_obs, _ = self.env.reset(seed=self.seed)
        self.obs = self.obs2tensor(reset_obs)
        session_start = self.agent_steps
        collect_t = train_t = 0.0
        while self.agent_steps < self.max_agent_steps:
            self.epoch_num += 1
            t = time.time()
            for _ in range(self.horizon_length):
                if self.agent_steps < self.learning_starts:
                    actions = torch.rand((self.num_actors, self.act_dim), device=self.device) * 2 - 1
                else:
                    actions = self.act(self.obs)
                if self.normalize_input:
                    self.running_mean_std.update(self.obs)
                self.step_env(actions, store=True)
                self.agent_steps += self.num_actors
            collect_t += time.time() - t

            t = time.time()
            cl, al, alpha, ent = [], [], [], []
            if self.agent_steps >= self.learning_starts and len(self.buffer) >= self.batch_size:
                for _ in range(self.updates_per_epoch):
                    c, a, al_, e = self.update()
                    cl.append(c); al.append(a); alpha.append(al_); ent.append(e)
            train_t += time.time() - t

            mean_rewards = self.episode_rewards.get_mean()
            success = self.episode_stats['success'].get_mean()
            fps = (self.agent_steps - session_start) / (time.time() - start)
            print(f'Agent Steps: {int(self.agent_steps // 1e3):04}K | FPS: {fps:.1f} | '
                  f'Collect Time: {collect_t / 60:.1f} min | Train RL Time: {train_t / 60:.1f} min | '
                  f'Current Best: {self.best_rewards:.2f} | Catch: {success:.3f} | '
                  f'Alpha: {alpha[-1].item() if alpha else float("nan"):.3f}', flush=True)

            log = {'metrics/episode_rewards_per_step': mean_rewards,
                   'metrics/episode_lengths_per_step': self.episode_lengths.get_mean(),
                   'metrics/episode_success_per_step': success}
            for k, m in self.episode_stats.items():
                if k != 'success':
                    log[f'episode/{k}'] = m.get_mean()
            if cl:
                log.update({'losses/critic_loss': torch.stack(cl).mean().item(),
                            'losses/actor_loss': torch.stack(al).mean().item(),
                            'info/alpha': alpha[-1].item(), 'info/entropy': torch.stack(ent).mean().item()})
            for k, v in log.items():
                self.writer.add_scalar(k, v, self.agent_steps)
            wandb.log(log, step=self.agent_steps)

            name = f'ep_{self.epoch_num}_step_{int(self.agent_steps // 1e6):04}m_reward_{mean_rewards:.2f}'
            if self.save_freq > 0:
                if self.epoch_num % self.save_freq == 0 and mean_rewards <= self.best_rewards:
                    self.save(os.path.join(self.nn_dir, name))
                self.save(os.path.join(self.nn_dir, 'last'))
            if mean_rewards > self.best_rewards and self.agent_steps >= self.learning_starts:
                prev = os.path.join(self.nn_dir, f'best_reward_{self.best_rewards:.2f}.pth')
                if os.path.exists(prev):
                    os.remove(prev)
                self.best_rewards = mean_rewards
                self.save(os.path.join(self.nn_dir, f'best_reward_{mean_rewards:.2f}'))
        print('max steps achieved')
        print('all time: %f min' % ((time.time() - start) / 60.0))

    def save(self, name):
        w = {'algo': 'SAC',
             'actor': self.actor.state_dict(), 'critic': self.critic.state_dict(),
             'critic_target': self.critic_target.state_dict(), 'log_alpha': self.log_alpha.detach().cpu(),
             'running_mean_std': self.running_mean_std.state_dict(),
             'training_state': {'agent_steps': int(self.agent_steps), 'epoch_num': int(self.epoch_num),
                                'best_rewards': float(self.best_rewards),
                                'actor_opt': self.actor_opt.state_dict(), 'critic_opt': self.critic_opt.state_dict(),
                                'alpha_opt': self.alpha_opt.state_dict()}}
        torch.save(w, f'{name}.pth.tmp')
        os.replace(f'{name}.pth.tmp', f'{name}.pth')

    def _load_nets(self, ckpt):
        self.actor.load_state_dict(ckpt['actor'])
        self.running_mean_std.load_state_dict(ckpt['running_mean_std'])

    def restore_train(self, fn):
        if not fn:
            return
        ckpt = torch.load(fn, map_location=self.device)
        self._load_nets(ckpt)
        self.critic.load_state_dict(ckpt['critic'])
        self.critic_target.load_state_dict(ckpt['critic_target'])
        with torch.no_grad():
            self.log_alpha.copy_(ckpt['log_alpha'])
        s = ckpt['training_state']
        self.actor_opt.load_state_dict(s['actor_opt'])
        self.critic_opt.load_state_dict(s['critic_opt'])
        self.alpha_opt.load_state_dict(s['alpha_opt'])
        self.agent_steps, self.epoch_num, self.best_rewards = s['agent_steps'], s['epoch_num'], s['best_rewards']
        # the replay buffer is not saved: the first updates after resuming wait for fresh data
        self.learning_starts = max(self.learning_starts, self.agent_steps + self.batch_size)
        print(f'Resuming SAC at {self.agent_steps} steps (replay buffer starts empty).')

    def restore_test(self, fn):
        self._load_nets(torch.load(fn, map_location=self.device))

    def test(self):
        self.actor.eval()
        reset_obs, _ = self.env.reset(seed=self.seed)
        self.obs = self.obs2tensor(reset_obs)
        steps = self.rollout_size
        while steps < self.max_test_steps:
            for _ in range(self.horizon_length):
                self.step_env(self.act(self.obs, deterministic=True), store=None)
            steps += self.rollout_size
            print("## Sample Length %d ##" % len(self.episode_test_rewards))
            print("mean_rewards: ", self.episode_test_rewards.get_mean())
            print("mean_lengths: ", self.episode_test_lengths.get_mean())
            for k, m in self.episode_test_stats.items():
                print("mean_{}: {:.3f}".format(k, m.get_mean()))
