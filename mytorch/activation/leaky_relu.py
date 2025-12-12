import numpy as np

from mytorch import Dependency, Tensor


def leaky_relu(x: Tensor, alpha: float = 0.01) -> Tensor:
    data = np.where(x.data > 0, x.data, alpha * x.data)
    req_grad = x.requires_grad

    if req_grad:

        def grad_fn(grad: np.ndarray):
            return grad * np.where(x.data > 0, 1.0, alpha)

        depends_on = [Dependency(x, grad_fn)]
    else:
        depends_on = []

    return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)
