import numpy as np

from mytorch import Dependency, Tensor


def tanh(x: Tensor) -> Tensor:
    data = np.tanh(x.data)
    req_grad = x.requires_grad

    if req_grad:

        def grad_fn(grad: np.ndarray):
            return grad * (1.0 - data**2)

        depends_on = [Dependency(x, grad_fn)]
    else:
        depends_on = []

    return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)
