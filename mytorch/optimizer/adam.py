from typing import Any, Dict, List

import numpy as np

from mytorch.layer import Layer
from mytorch.optimizer import Optimizer


class Adam(Optimizer):
    def __init__(
        self,
        layers: List[Layer],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        super().__init__(layers)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.states: Dict["Tensor", Dict[str, Any]] = {}
        self._init_states()

    def _init_states(self):
        for layer in self.layers:
            for param in layer.parameters():
                if param.requires_grad:
                    self.states[param] = {
                        "step": 0,
                        "m": np.zeros_like(param.data),
                        "v": np.zeros_like(param.data),
                    }

    def step(self):
        for layer in self.layers:
            for param in layer.parameters():
                if not param.requires_grad or param.grad is None:
                    continue
                state = self.states[param]
                state["step"] += 1
                t = state["step"]
                g = param.grad.data

                m = self.beta1 * state["m"] + (1 - self.beta1) * g
                v = self.beta2 * state["v"] + (1 - self.beta2) * (g**2)

                m_hat = m / (1 - self.beta1**t)
                v_hat = v / (1 - self.beta2**t)

                param.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

                state["m"] = m
                state["v"] = v
