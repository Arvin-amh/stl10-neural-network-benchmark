import numpy as np

from mytorch import Dependency, Tensor


def relu(x: Tensor) -> Tensor:
    data = np.maximum(x.data, 0)
    req_grad = x.requires_grad

    if req_grad:

        def grad_fn(grad: np.ndarray):
            return grad * np.where(
                x.data < 0, np.zeros_like(x.data), np.ones_like(x.data)
            )

        depends_on = [Dependency(x, grad_fn)]
    else:
        depends_on = []
    return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)
