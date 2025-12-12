import numpy as np
from mytorch import Tensor, Dependency

def flatten(x: Tensor) -> Tensor:
    original_shape = x.shape
    data = x.data.reshape(x.shape[0], -1)
    
    req_grad = x.requires_grad
    depends_on = []

    if req_grad:
        def grad_fn(grad: np.ndarray):
            return grad.reshape(original_shape)

        depends_on = [Dependency(x, grad_fn)]

    return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)
