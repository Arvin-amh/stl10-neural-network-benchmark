import numpy as np

from mytorch import Tensor
from mytorch.layer import Layer
from mytorch.util import initializer


class Linear(Layer):
    def __init__(
        self, inputs: int, outputs: int, need_bias: bool = False, mode="xavier"
    ) -> None:
        self.inputs = inputs
        self.outputs = outputs
        self.need_bias = need_bias
        self.weight: Tensor = None
        self.bias: Tensor = None
        self.initialize_mode = mode

        self.initialize()

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight
        if self.need_bias:
            out = out + self.bias
        return out

    def initialize(self):
        self.weight = Tensor(
            data=initializer((self.inputs, self.outputs), self.initialize_mode),
            requires_grad=True,
        )
        if self.need_bias:
            self.bias = Tensor(
                data=initializer((self.outputs), "zero"), requires_grad=True
            )

    def zero_grad(self):
        self.weight.zero_grad()
        if self.need_bias:
            self.bias.zero_grad()

    def parameters(self):
        param = [self.weight]
        if self.need_bias:
            param.append(self.bias)
        return param

    def __str__(self) -> str:
        return "linear - total param: {} - in: {}, out: {}".format(
            self.inputs * self.outputs, self.inputs, self.outputs
        )
