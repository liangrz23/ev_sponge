from .pi_DF import DemandFollowingPolicy
from .pi_F import FixedPricePolicy
from .pi_G import GreedyPolicy
from .pi_KM import KMeansPolicy
from .pi_MPC import MPCPolicy
from .pi_S import SpongePolicy

POLICY_BUILDERS = {
    "pi_S": lambda d: SpongePolicy(d),
    "pi_S_dagger": lambda d: SpongePolicy(d, exact_state=True),
    "pi_G": GreedyPolicy,
    "pi_F_35": lambda d: FixedPricePolicy(d, 35),
    "pi_F_45": lambda d: FixedPricePolicy(d, 45),
    "pi_F_55": lambda d: FixedPricePolicy(d, 55),
    "pi_demand_follow": DemandFollowingPolicy,
    "pi_kmeans": KMeansPolicy,
    "pi_stoch_mpc": lambda d: MPCPolicy(d, "stochastic"),
    "pi_robust_mpc": lambda d: MPCPolicy(d, "robust"),
    "pi_ppo": None,
}
ALL_POLICIES = list(POLICY_BUILDERS)


def make_policy(name, data):
    if name == "pi_ppo":
        from .pi_PPO import PPOPolicy
        return PPOPolicy(data)
    return POLICY_BUILDERS[name](data)
