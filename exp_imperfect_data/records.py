from __future__ import annotations

import copy
import random

import numpy as np
from scipy.stats import truncnorm

from utility.reward import EpisodeMetrics
from utility.state_estimation import StateEstimator, distribution_from_taxis

POST_CHARGE_MAX = 0.994


def charge_probability_table(cfg, soc_charging) -> np.ndarray:
    soc = np.arange(soc_charging.shape[0]) / 100
    q = np.zeros((soc_charging.shape[1], len(soc)))
    q[:, :-1] = np.minimum(1.0, soc_charging[:-1].sum(axis=2).T / (1.0 - soc[:-1]))
    return q


class ImperfectEstimator(StateEstimator):
    def __init__(self, cfg, level, inject, impute):
        super().__init__(cfg.lookahead, cfg.consumption_rate, cfg.n_bin, cfg.N)
        self.cfg, self.level, self.inject, self.impute = cfg, level, inject, impute
        self.warmup = cfg.lookahead
        self.price_index = {}

    def observe(self, t, price_index, current_socs, next_socs):
        self.price_index[t] = price_index
        self.record_charging(t, current_socs, next_socs)

    def estimate(self, t):
        return self.predict_distribution(t)


class NoisyEstimator(ImperfectEstimator):
    GHOST_SOC = 0.005

    def observe(self, t, price_index, current_socs, next_socs):
        self.price_index[t] = price_index
        sigma = self.level
        if sigma > 0 and current_socs:
            y_pre = np.clip(np.asarray(current_socs) + self.inject.normal(0.0, sigma, len(current_socs)), 0.0, 1.0)
            y_post = np.clip(np.asarray(next_socs) + self.inject.normal(0.0, sigma, len(next_socs)), 0.0, 1.0)
            lo, hi = 1 - self.consumption_rate, POST_CHARGE_MAX
            post = truncnorm.rvs((lo - y_post) / sigma, (hi - y_post) / sigma, loc=y_post, scale=sigma,
                                 random_state=self.impute)
            current_socs = np.clip(y_pre, 0.0, self.cfg.b).tolist()
            next_socs = np.round(post, 2).tolist()
        self.record_charging(t, current_socs, next_socs)

    def socs_to_distribution(self, socs):
        if self.level <= 0:
            return super().socs_to_distribution(socs)
        count = np.zeros(self.n_bin)
        for soc in socs:
            if soc >= self.GHOST_SOC:
                count[min(round(soc * self.n_bin), self.n_bin - 1)] += 1
        return count / count.sum() if count.sum() > 0 else np.full(self.n_bin, 1.0 / self.n_bin)


class MissingEstimator(ImperfectEstimator):
    def observe(self, t, price_index, current_socs, next_socs):
        self.price_index[t] = price_index
        p = self.level
        if p > 0 and current_socs:
            keep = self.inject.random(len(current_socs)) >= p
            current_socs = [x for x, k in zip(current_socs, keep) if k]
            next_socs = [x for x, k in zip(next_socs, keep) if k]
            if current_socs:
                n_lost = int(self.impute.negative_binomial(len(current_socs), 1 - p))
                i = self.impute.integers(0, len(current_socs), n_lost)
                current_socs = current_socs + [current_socs[j] for j in i]
                next_socs = next_socs + [next_socs[j] for j in i]
        self.record_charging(t, current_socs, next_socs)


class IncompleteEstimator(ImperfectEstimator):
    FULL_PROB = 0.08

    def observe(self, t, price_index, current_socs, next_socs):
        self.price_index[t] = price_index
        p = self.level
        if p > 0 and current_socs:
            u = self.inject.random(len(current_socs))
            pre = [x for x, ui in zip(current_socs, u) if ui >= p]
            post = [y for y, ui in zip(next_socs, u) if ui >= p]
            pre_only = [x for x, ui in zip(current_socs, u) if p / 2 <= ui < p]
            post_only = [y for y, ui in zip(next_socs, u) if ui < p / 2]
            lo = 1 - self.consumption_rate
            imputed_post = []
            for _ in pre_only:
                if self.impute.random() < self.FULL_PROB:
                    imputed_post.append(POST_CHARGE_MAX)
                elif post:
                    imputed_post.append(post[self.impute.integers(len(post))])
                else:
                    imputed_post.append(round(float(self.impute.uniform(lo, POST_CHARGE_MAX)), 2))
            imputed_pre = [pre[self.impute.integers(len(pre))] for _ in post_only] if pre else []
            post_only = post_only if pre else []
            current_socs = pre + pre_only + imputed_pre
            next_socs = post + imputed_post + post_only
        self.record_charging(t, current_socs, next_socs)


class DelayedEstimator(ImperfectEstimator):
    FULL_PROB = 0.2

    def __init__(self, cfg, level, inject, impute, charge_probability):
        super().__init__(cfg, level, inject, impute)
        self.d = int(level)
        self.warmup = cfg.lookahead + self.d
        self.q = charge_probability
        self.pending = {}
        self.post_hist = np.zeros(101)

    def observe(self, t, price_index, current_socs, next_socs):
        self.price_index[t] = price_index
        self.pending[t] = (list(current_socs), list(next_socs))

    def deliver(self, t):
        for tau in sorted(tau for tau in self.pending if tau <= t - self.d - 1):
            current_socs, next_socs = self.pending.pop(tau)
            self.record_charging(tau, current_socs, next_socs)
            for y in next_socs:
                self.post_hist[min(int(round(y * 100)), 100)] += 1

    def estimate(self, t):
        self.deliver(t)
        if self.d == 0:
            return self.predict_distribution(t)
        socs = np.asarray(self.predict_socs(t - self.d), dtype=float)
        post_p = self.post_hist / self.post_hist.sum()
        synthetic = {}
        for tau in range(t - self.d, t):
            q = self.q[self.price_index[tau], np.clip(np.round(socs * 100).astype(int), 0, 100)]
            charging = self.impute.random(len(socs)) < q
            post = self.impute.choice(101, size=int(charging.sum()), p=post_p) / 100
            post = np.where(self.impute.random(len(post)) < self.FULL_PROB, POST_CHARGE_MAX, post)
            synthetic[tau] = {"current_socs": socs[charging].tolist(), "next_socs": post.tolist()}
            socs = np.maximum(0.0, socs - self.consumption_rate - self.impute.uniform(-0.01, 0.01, len(socs)))
            socs[charging] = post
        self.charging_records.update(synthetic)
        try:
            return self.predict_distribution(t)
        finally:
            for tau in synthetic:
                del self.charging_records[tau]


def make_estimator(defect: str, cfg, level: float, inject, impute, soc_charging):
    if defect == "delayed":
        return DelayedEstimator(cfg, level, inject, impute, charge_probability_table(cfg, soc_charging))
    cls = {"noisy": NoisyEstimator, "missing": MissingEstimator, "incomplete": IncompleteEstimator}[defect]
    return cls(cfg, level, inject, impute)


def run_episode_imperfect(policy, cfg, fleet_template, demand_array, seed: int, estimator, n_hour: int = None,
                         demand_draw=None) -> dict:
    n_hour = n_hour or cfg.n_hour
    random.seed(seed)
    np.random.seed(seed)
    if demand_draw is not None:
        random.choices(demand_draw[0], k=n_hour + 10, weights=demand_draw[1])
    taxis = copy.deepcopy(fleet_template)
    metrics = EpisodeMetrics(cfg)
    for h in range(n_hour):
        if h < estimator.warmup:
            distribution = distribution_from_taxis(taxis, cfg.n_bin, cfg.N)
        else:
            distribution = estimator.estimate(h)
        lambda_vector = policy.act(h, distribution, demand_array[h])
        station_charging = np.zeros(cfg.M)
        charging_socs, next_socs = [], []
        for taxi in taxis:
            init_soc = taxi.soc
            charging, station, soc, _, _ = taxi.step_evenly_charging_with_round(lambda_vector, with_random=True)
            if charging:
                station_charging[station] += 1 - init_soc
                charging_socs.append(init_soc)
                next_socs.append(soc)
        price_index = int(np.flatnonzero((cfg.lambda_array == lambda_vector).all(axis=1))[0])
        estimator.observe(h, price_index, charging_socs, next_socs)
        metrics.add(lambda_vector, station_charging, demand_array[h])
    return {"seed": seed, **metrics.result(n_hour)}
