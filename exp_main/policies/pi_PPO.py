from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .pi_MPC import valid_action_indices


def obs_dim(cfg) -> int:
    return cfg.n_bin + 2 * cfg.M


def demand_obs(demand, avg) -> np.ndarray:
    obs = np.empty(2 * len(avg), dtype=np.float32)
    for m in range(len(avg)):
        lo, hi = demand[m]
        obs[2 * m] = float(lo / avg[m])
        obs[2 * m + 1] = float(hi / avg[m])
    return obs


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, hidden: int, n_actions: int):
        super().__init__()
        self.n_actions = n_actions
        self.input_norm = nn.LayerNorm(obs_dim)
        self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.orthogonal_(mod.weight, gain=np.sqrt(2))
                nn.init.zeros_(mod.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(self, obs):
        x = self.trunk(self.input_norm(obs))
        return self.actor(x), self.critic(x).squeeze(-1)

    def get_action_and_value(self, obs, action=None):
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

    def get_value(self, obs):
        return self.forward(obs)[1]

    def greedy_action(self, obs):
        return self.forward(obs)[0].argmax(dim=-1)


class PPOPolicy:
    name = "pi_ppo"
    state_input = "estimated"

    def __init__(self, data, hidden: int = 256, device: str = None):
        cfg = data.cfg
        self.avg = np.asarray(data.average_station_charging, dtype=np.float64)
        self.lam = cfg.lambda_array[valid_action_indices(cfg)]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ActorCritic(obs_dim(cfg), hidden, len(self.lam)).to(self.device)
        self.model.load_state_dict(torch.load(data.ppo_model_path, map_location=self.device,
                                                     weights_only=True))
        self.model.eval()

    def act(self, h, distribution, demand):
        obs = np.concatenate([distribution.astype(np.float32), demand_obs(demand, self.avg)])[None]
        with torch.no_grad():
            a = self.model.greedy_action(torch.from_numpy(obs).to(self.device))[0].item()
        return self.lam[a].copy()
