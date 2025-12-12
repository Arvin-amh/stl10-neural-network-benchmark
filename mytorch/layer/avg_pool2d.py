from mytorch import Tensor, Dependency
from mytorch.layer import Layer
from mytorch.util.im2col import im2col_indices, col2im_indices
import numpy as np

class AvgPool2d(Layer):
    def __init__(self, kernel_size, stride=None, padding=0) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def forward(self, x: Tensor) -> Tensor:
        N, C, H, W = x.shape
        
        # Robust unpacking
        KH, KW = self.kernel_size if isinstance(self.kernel_size, tuple) else (self.kernel_size, self.kernel_size)
        SH, SW = self.stride if isinstance(self.stride, tuple) else (self.stride, self.stride)
        PH = self.padding[0] if isinstance(self.padding, tuple) else self.padding

        H_out = (H + 2 * PH - KH) // SH + 1
        W_out = (W + 2 * PH - KW) // SW + 1

        x_cols = im2col_indices(x.data, KH, KW, padding=PH, stride=SH)
        x_cols = x_cols.reshape(C, KH * KW, -1)
        
        out = np.mean(x_cols, axis=1)
        
        out = out.reshape(C, H_out, W_out, N)
        out = out.transpose(3, 0, 1, 2)

        req_grad = x.requires_grad
        depends_on = []

        if req_grad:
            def grad_fn(grad):
                grad_val = grad / (KH * KW)
                grad_flat = grad_val.transpose(1, 2, 3, 0).reshape(C, -1)
                
                dX_cols = np.tile(grad_flat[:, None, :], (1, KH * KW, 1))
                dX_cols = dX_cols.reshape(C * KH * KW, -1)
                
                dX = col2im_indices(dX_cols, x.shape, KH, KW, padding=PH, stride=SH)
                return dX

            depends_on.append(Dependency(x, grad_fn))

        return Tensor(data=out, requires_grad=req_grad, depends_on=depends_on)
