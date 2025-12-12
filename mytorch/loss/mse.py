import numpy as np

from mytorch import Dependency, Tensor


def MeanSquaredError(preds: Tensor, actual: Tensor) -> Tensor:
    data = np.mean((preds.data - actual.data) ** 2)
    req_grad = preds.requires_grad or actual.requires_grad

    depends_on = []
    if preds.requires_grad:

        def grad_fn_preds(grad: np.ndarray) -> np.ndarray:
            return 2 * (preds.data - actual.data) / preds.data.size * grad

        depends_on.append(Dependency(preds, grad_fn_preds))
    if actual.requires_grad:

        def grad_fn_actual(grad: np.ndarray) -> np.ndarray:
            return -2 * (preds.data - actual.data) / actual.data.size * grad

        depends_on.append(Dependency(actual, grad_fn_actual))

    return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)
