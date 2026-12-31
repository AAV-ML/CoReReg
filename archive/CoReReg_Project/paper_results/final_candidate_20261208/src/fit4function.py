"""Fit4Function author architecture replica: legacy hard-sigmoid LSTM140/20.
Source: https://github.com/vector-engineering/fit4function/blob/main/utils_f4f.py
Original gate semantics were previously checked against the official HDF5 fixture.
Uses the original ARNDCQEGHILKMFPSTWYV alphabet, not canonical sorted indices.
"""
import torch
from torch import nn
from torch.nn import functional as F
ALPHABET='ARNDCQEGHILKMFPSTWYV'
class Recurrent(nn.Module):
    def __init__(self,n,h):
        super().__init__()
        self.K=nn.Parameter(torch.empty(n,4*h));self.U=nn.Parameter(torch.empty(h,4*h))
        self.b=nn.Parameter(torch.zeros(4*h))
        nn.init.xavier_uniform_(self.K);nn.init.orthogonal_(self.U)
        with torch.no_grad():self.b[h:2*h].fill_(1.)
    def forward(self,x):
        projected=x@self.K+self.b
        hidden=x.new_zeros(x.shape[0],self.U.shape[0]);cell=hidden;states=[]
        for token in projected.unbind(1):
            i,f,c,o=(hidden@self.U+token).chunk(4,dim=1)
            cell=(f*.2+.5).clamp(0,1)*cell+(i*.2+.5).clamp(0,1)*c.tanh()
            hidden=(o*.2+.5).clamp(0,1)*cell.tanh();states.append(hidden)
        return torch.stack(states,dim=1)

class Model(nn.Module):
    def __init__(self):
        super().__init__();self.first=Recurrent(20,140);self.second=Recurrent(140,20)
        self.fc=nn.Linear(20,1);nn.init.xavier_uniform_(self.fc.weight);nn.init.zeros_(self.fc.bias)
    def forward(self,x):return self.fc(self.second(self.first(F.one_hot(x,20).float()))[:,-1]).flatten()
