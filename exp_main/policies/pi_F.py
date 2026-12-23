from __future__ import annotations

import numpy as np


class FixedPricePolicy:
    state_input = "none"

    def __init__(self, data, price: float):
        self.name = f"pi_F_{int(price)}"
        self.lambda_vector = np.full(data.cfg.M, float(price))

    def act(self, h, distribution, demand):
        return self.lambda_vector
