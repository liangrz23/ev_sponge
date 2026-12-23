#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from torch.optim import Adam

from ..data.data_loader import load_data
from ..policies.pi_MPC import valid_action_indices
from ..policies.pi_PPO import ActorCritic, demand_obs, obs_dim

REWARD_SCALE, REWARD_LO, REWARD_HI = 30_000.0, -2.0, 2.0


def bc_dataset(G_valid, F_valid, V, soc_obs, dem_obs, gamma):
    Q = G_valid + gamma * V[F_valid][:, :, None]
    labels = np.argmax(Q, axis=1)
    S, K = labels.shape
    obs = np.concatenate([soc_obs[np.repeat(np.arange(S), K)], dem_obs[np.tile(np.arange(K), S)]], axis=1)
    return obs.astype(np.float32), labels.ravel().astype(np.int64)


def bc_train(model, obs, labels, n_epochs, batch, lr, device):
    opt = Adam(list(model.actor.parameters()) + list(model.trunk.parameters())
               + list(model.input_norm.parameters()), lr=lr)
    obs_t, lab_t = torch.from_numpy(obs).to(device), torch.from_numpy(labels).to(device)
    n, best_acc, log_step = len(obs_t), 0.0, max(1, n_epochs // 20)
    for ep in range(n_epochs):
        perm = torch.randperm(n, device=device)
        ep_loss = 0.0
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            loss = Fnn.cross_entropy(model(obs_t[idx])[0], lab_t[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item()
        if (ep + 1) % log_step == 0 or ep == n_epochs - 1:
            with torch.no_grad():
                m = min(20_000, n)
                acc = (model(obs_t[:m])[0].argmax(1) == lab_t[:m]).float().mean().item()
            best_acc = max(best_acc, acc)
            print(f"  [BC ep {ep + 1:3d}] loss={ep_loss:.3f} acc={acc:.4f}", flush=True)
    return best_acc


class VecTabularEnv:
    def __init__(self, n_envs, F_valid, G_valid, H, soc_obs, dem_obs, episode_len):
        self.n, self.Fv, self.Gv, self.H = n_envs, F_valid, G_valid, H
        self.soc, self.dem, self.eplen = soc_obs, dem_obs, episode_len
        self.reset()

    def reset(self):
        self.s = np.random.randint(0, self.soc.shape[0], self.n)
        self.k = np.random.choice(len(self.H), self.n, p=self.H)
        self.steps = np.zeros(self.n, dtype=np.int32)
        return self._obs()

    def _obs(self):
        return np.concatenate([self.soc[self.s], self.dem[self.k]], axis=1).astype(np.float32)

    def step(self, a):
        raw = self.Gv[self.s, a, self.k]
        rew = np.clip(raw / REWARD_SCALE, REWARD_LO, REWARD_HI).astype(np.float32)
        next_s = self.Fv[self.s, a].astype(np.int32)
        next_k = np.random.choice(len(self.H), self.n, p=self.H)
        self.steps += 1
        done = (self.steps >= self.eplen).astype(np.float32)
        rst = done.astype(bool)
        if rst.any():
            next_s[rst] = np.random.randint(0, self.soc.shape[0], rst.sum())
            self.steps[rst] = 0
        self.s, self.k = next_s, next_k
        return self._obs(), rew, done, float(raw.mean())


def compute_gae(rews, dones, vals, last_vals, gamma, lam):
    advs, gae = torch.zeros_like(rews), torch.zeros_like(last_vals)
    for t in reversed(range(rews.shape[0])):
        nv = last_vals if t == rews.shape[0] - 1 else vals[t + 1]
        delta = rews[t] + gamma * nv * (1 - dones[t]) - vals[t]
        gae = delta + gamma * lam * (1 - dones[t]) * gae
        advs[t] = gae
    return advs, advs + vals


def ppo_update(model, opt, obs, acts, old_logp, advs, rets, a):
    stat = {"pg": [], "vf": [], "ent": [], "kl": []}
    for _ in range(a.n_ppo_epochs):
        perm = torch.randperm(len(obs), device=obs.device)
        for s in range(0, len(obs), a.minibatch):
            idx = perm[s:s + a.minibatch]
            adv = (advs[idx] - advs[idx].mean()) / (advs[idx].std() + 1e-8)
            _, logp, ent, val = model.get_action_and_value(obs[idx], acts[idx])
            ratio = (logp - old_logp[idx]).exp()
            pg = -torch.min(ratio * adv, ratio.clamp(1 - a.clip_eps, 1 + a.clip_eps) * adv).mean()
            vf = ((val - rets[idx]) ** 2).mean()
            loss = pg + a.vf_coef * vf - a.entropy_coef * ent.mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            opt.step()
            stat["pg"].append(pg.item()); stat["vf"].append(vf.item())
            stat["ent"].append(ent.mean().item()); stat["kl"].append((old_logp[idx] - logp).mean().item())
    return {k: float(np.mean(v)) for k, v in stat.items()}


def eval_tabular(model, F_valid, G_valid, H, soc_obs, dem_obs, n_eps, ep_len, device):
    model.eval()
    returns = []
    with torch.no_grad():
        for _ in range(n_eps):
            s, k, ret = int(np.random.randint(0, soc_obs.shape[0])), int(np.random.choice(len(H), p=H)), 0.0
            for _ in range(ep_len):
                obs = torch.from_numpy(np.concatenate([soc_obs[s], dem_obs[k]])[None].astype(np.float32)).to(device)
                a = model.greedy_action(obs)[0].item()
                ret += float(G_valid[s, a, k])
                s, k = int(F_valid[s, a]), int(np.random.choice(len(H), p=H))
            returns.append(ret / ep_len)
    model.train()
    return float(np.mean(returns))


def main():
    p = argparse.ArgumentParser()
    for name, typ, default in [("bc_epochs", int, 500), ("bc_lr", float, 5e-4), ("bc_batch", int, 512),
                               ("ppo_updates", int, 3000), ("n_envs", int, 16), ("n_steps", int, 512),
                               ("n_ppo_epochs", int, 10), ("minibatch", int, 512), ("clip_eps", float, 0.2),
                               ("actor_lr", float, 3e-4), ("critic_lr", float, 1e-3), ("entropy_coef", float, 0.05),
                               ("vf_coef", float, 0.5), ("grad_clip", float, 0.5), ("gae_lambda", float, 0.95),
                               ("episode_len", int, 500), ("hidden", int, 256), ("log_every", int, 50),
                               ("eval_every", int, 200), ("eval_eps", int, 200)]:
        p.add_argument(f"--{name}", type=typ, default=default)
    p.add_argument("--save_dir", default=str(Path(__file__).resolve().parents[1] / "results" / "ppo_train"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    save_dir = Path(a.save_dir); save_dir.mkdir(parents=True, exist_ok=True)

    data = load_data(SimpleNamespace(seed=None, policies=["pi_S"]))
    cfg, sp = data.cfg, data.sponge
    valid = valid_action_indices(cfg)
    G_valid, F_valid = sp.G[:, valid, :], sp.F[:, valid]
    H = sp.H / sp.H.sum()
    soc_obs = sp.centers.astype(np.float32)
    avg = np.asarray(data.average_station_charging, dtype=np.float64)
    dem_obs = np.array([demand_obs(d, avg) for d in data.demand_set], dtype=np.float32)
    D = obs_dim(cfg)

    model = ActorCritic(D, a.hidden, len(valid)).to(a.device)
    obs, labels = bc_dataset(G_valid, F_valid, sp.V, soc_obs, dem_obs, cfg.gamma)
    acc = bc_train(model, obs, labels, a.bc_epochs, a.bc_batch, a.bc_lr, a.device)
    torch.save(model.state_dict(), save_dir / "bc_pretrained.pt")
    print(f"BC done, best accuracy {acc:.4f}")

    opt = Adam([{"params": list(model.actor.parameters()) + list(model.trunk.parameters())
                 + list(model.input_norm.parameters()), "lr": a.actor_lr},
                {"params": model.critic.parameters(), "lr": a.critic_lr}])
    env = VecTabularEnv(a.n_envs, F_valid, G_valid, H, soc_obs, dem_obs, a.episode_len)
    obs_cur = torch.from_numpy(env.reset()).to(a.device)
    T, N = a.n_steps, a.n_envs
    b_obs = torch.zeros(T, N, D, device=a.device)
    b_act = torch.zeros(T, N, device=a.device, dtype=torch.long)
    b_rew, b_done, b_val, b_logp = (torch.zeros(T, N, device=a.device) for _ in range(4))
    best, t0 = -np.inf, time.time()
    for upd in range(a.ppo_updates):
        raw = []
        with torch.no_grad():
            for t in range(T):
                act, logp, _, val = model.get_action_and_value(obs_cur)
                nobs, rew, done, rm = env.step(act.cpu().numpy())
                raw.append(rm)
                b_obs[t], b_act[t], b_val[t], b_logp[t] = obs_cur, act, val, logp
                b_rew[t] = torch.from_numpy(rew).to(a.device)
                b_done[t] = torch.from_numpy(done).to(a.device)
                obs_cur = torch.from_numpy(nobs).to(a.device)
            last_v = model.get_value(obs_cur)
        advs, rets = compute_gae(b_rew, b_done, b_val, last_v, cfg.gamma, a.gae_lambda)
        stats = ppo_update(model, opt, b_obs.reshape(T * N, D), b_act.reshape(-1), b_logp.reshape(-1),
                           advs.reshape(-1), rets.reshape(-1), a)
        if (upd + 1) % a.log_every == 0:
            print(f"  [PPO {upd + 1:4d}] pg={stats['pg']:+.3f} vf={stats['vf']:.3f} ent={stats['ent']:.3f} "
                  f"kl={stats['kl']:.4f} raw={np.mean(raw):+,.0f} {(time.time() - t0) / 60:.1f}min", flush=True)
        if (upd + 1) % a.eval_every == 0:
            profit = eval_tabular(model, F_valid, G_valid, H, soc_obs, dem_obs, a.eval_eps, a.episode_len, a.device)
            if profit > best:
                best = profit
                torch.save(model.state_dict(), save_dir / "best_model.pt")
            print(f"  tabular eval [{upd + 1}]: {profit:+,.0f} (best {best:+,.0f})", flush=True)
            with open(save_dir / "training_log.csv", "a", newline="") as f:
                csv.writer(f).writerow([upd + 1, profit, stats["pg"], stats["vf"], stats["ent"], stats["kl"]])
    torch.save(model.state_dict(), save_dir / "final_model.pt")


if __name__ == "__main__":
    main()
