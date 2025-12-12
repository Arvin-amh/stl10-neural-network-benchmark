import numpy as np

from mytorch import Dependency, Tensor


def softmax(x: Tensor) -> Tensor:
    x_max = np.max(x.data, axis=-1, keepdims=True)
    exps = np.exp(x.data - x_max)
    data = exps / np.sum(exps, axis=-1, keepdims=True)
    req_grad = x.requires_grad

    if req_grad:

        def grad_fn(grad: np.ndarray):
            s_dot_g = np.sum(data * grad, axis=-1, keepdims=True)
            return grad * data - data * s_dot_g

        depends_on = [Dependency(x, grad_fn)]
    else:
        depends_on = []

    return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)
