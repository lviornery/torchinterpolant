# torchinterpolant
Adds 1-d interpolation of arbitrarily-sized data to pytorch via an interpolant object

Based on https://github.com/pytorch/pytorch/issues/50334#issuecomment-2304751532, but with a callable interpolant object for repeated use and efficient precalculation

# Installation
pip install torchinterpolant

# Usage

```
import torch
from torchinterpolant import TorchInterpolant


xp = torch.tensor([0.0,1.0])
fp = torch.tensor([1.0,2.0])

interpolant = TorchInterpolant(xp,fp,extrapolate='linear')

interpolant(torch.tensor([0.5,0.7]))
```
