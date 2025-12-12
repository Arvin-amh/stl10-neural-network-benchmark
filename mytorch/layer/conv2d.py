from mytorch import Tensor, Dependency
from mytorch.layer import Layer
from mytorch.util.im2col import im2col_indices, col2im_indices
import numpy as np

class Conv2d(Layer):
    def __init__(self, in_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(0, 0), need_bias: bool = True, mode="he") -> None:
        super().__init__(need_bias)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.need_bias = need_bias
        self.weight: Tensor = None
        self.bias: Tensor = None
        self.initialize_mode = mode
        self.initialize()

    def initialize(self):
        # Normalize kernel size for shape calculation
        kh, kw = self.kernel_size if isinstance(self.kernel_size, tuple) else (self.kernel_size, self.kernel_size)
        
        # Shape: (Out, In, KH, KW)
        k_shape = (self.out_channels, self.in_channels, kh, kw)
        fan_in = self.in_channels * kh * kw
        
        if self.initialize_mode == "xavier":
            scale = np.sqrt(6.0 / (fan_in + self.out_channels))
            w_data = np.random.uniform(-scale, scale, k_shape)
        else: # He
            scale = np.sqrt(2.0 / fan_in)
            w_data = np.random.normal(0, scale, k_shape)

        self.weight = Tensor(data=w_data, requires_grad=True)
        if self.need_bias:
            self.bias = Tensor(data=np.zeros(self.out_channels), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        N, C, H, W = x.shape
        
        # Robust unpacking (Handle both int and tuple inputs)
        KH, KW = self.kernel_size if isinstance(self.kernel_size, tuple) else (self.kernel_size, self.kernel_size)
        SH, SW = self.stride if isinstance(self.stride, tuple) else (self.stride, self.stride)
        PH, PW = self.padding if isinstance(self.padding, tuple) else (self.padding, self.padding)

        H_out = (H + 2 * PH - KH) // SH + 1
        W_out = (W + 2 * PW - KW) // SW + 1

        # im2col
        x_cols = im2col_indices(x.data, KH, KW, padding=PH, stride=SH)
        
        w_reshaped = self.weight.data.reshape(self.out_channels, -1)
        out = w_reshaped @ x_cols
        
        out = out.reshape(self.out_channels, H_out, W_out, N)
        out = out.transpose(3, 0, 1, 2)

        if self.need_bias:
            out += self.bias.data.reshape(1, -1, 1, 1)

        req_grad = x.requires_grad or self.weight.requires_grad
        depends_on = []

        if req_grad:
            def grad_fn_x(grad):
                grad_reshaped = grad.transpose(1, 2, 3, 0).reshape(self.out_channels, -1)
                dX_cols = w_reshaped.T @ grad_reshaped
                dX = col2im_indices(dX_cols, x.shape, KH, KW, padding=PH, stride=SH)
                return dX

            def grad_fn_w(grad):
                grad_reshaped = grad.transpose(1, 2, 3, 0).reshape(self.out_channels, -1)
                dW = grad_reshaped @ x_cols.T
                return dW.reshape(self.weight.shape)

            def grad_fn_b(grad):
                return np.sum(grad, axis=(0, 2, 3))

            if x.requires_grad:
                depends_on.append(Dependency(x, grad_fn_x))
            if self.weight.requires_grad:
                depends_on.append(Dependency(self.weight, grad_fn_w))
            if self.need_bias and self.bias.requires_grad:
                depends_on.append(Dependency(self.bias, grad_fn_b))

        return Tensor(data=out, requires_grad=req_grad, depends_on=depends_on)
    
    def parameters(self):
        params = [self.weight]
        if self.need_bias:
            params.append(self.bias)
        return params

    def zero_grad(self):
        self.weight.zero_grad()
        if self.need_bias:
            self.bias.zero_grad()
