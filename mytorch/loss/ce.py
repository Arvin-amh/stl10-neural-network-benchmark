import numpy as np

from mytorch import Dependency, Tensor


def CategoricalCrossEntropy(preds: Tensor, label: Tensor) -> Tensor:
    epsilon = 1e-8
    data = -np.mean(np.sum(label.data * np.log(preds.data + epsilon), axis=-1))

    req_grad = preds.requires_grad or label.requires_grad
    depends_on = []

    def get_batch_size(arr: np.ndarray) -> int:
        if arr.ndim > 1:
            return arr.shape[0]
        return 1

    if preds.requires_grad:

        def grad_fn_preds(grad: np.ndarray) -> np.ndarray:
            batch_size = get_batch_size(preds.data)
            return (-label.data / (preds.data + epsilon)) / batch_size * np.sum(grad)

        depends_on.append(Dependency(preds, grad_fn_preds))

    if label.requires_grad:

        def grad_fn_label(grad: np.ndarray) -> np.ndarray:
            batch_size = get_batch_size(label.data)
            return -np.log(preds.data + epsilon) / batch_size * np.sum(grad)

        depends_on.append(Dependency(label, grad_fn_label))

    return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)
