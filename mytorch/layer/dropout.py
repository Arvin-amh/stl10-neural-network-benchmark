import numpy as np
from mytorch import Tensor, Dependency
from mytorch.layer import Layer

class Dropout(Layer):
    def __init__(self, p=0.5) -> None:
        super().__init__()
        self.p = p
        self.mode = 'train'

    def train(self):
        self.mode = 'train'
    
    def eval(self):
        self.mode = 'eval'

    def forward(self, x: Tensor) -> Tensor:
        if self.mode == 'eval':
            return x
        
        mask = np.random.binomial(1, 1 - self.p, size=x.data.shape) / (1 - self.p)
        data = x.data * mask
        
        req_grad = x.requires_grad
        depends_on = []
        if req_grad:
            def grad_fn(grad):
                return grad * mask
            depends_on.append(Dependency(x, grad_fn))
            
        return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)
