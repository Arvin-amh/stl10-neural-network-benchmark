import numpy as np

from mytorch import Dependency, Tensor


def sigmoid(x: Tensor) -> Tensor:
    data = 1.0 / (1.0 + np.exp(-x.data))
    req_grad = x.requires_grad

    if req_grad:

        def grad_fn(grad: np.ndarray):
            return grad * data * (1.0 - data)

        depends_on = [Dependency(x, grad_fn)]
    else:
        depends_on = []

    return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)
