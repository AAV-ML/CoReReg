"""Frozen seven-residue model. TabM and AMFormer-derived AMFusion retain attribution.
No physicochemical encoder or additional normalization is present in this model.
AMFusion's already-existing LayerNorm is retained unchanged.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tabm import TabM
ALPHABET='ACDEFGHIKLMNPQRSTVWY'

def encode(sequences):
    sequences=list(sequences)
    if any(not isinstance(s,str) or len(s)!=7 or not set(s)<=set(ALPHABET) for s in sequences):
        raise ValueError('Expected exactly seven canonical amino acids; no padding or unknown symbols.')
    return np.array([[ALPHABET.index(a) for a in s] for s in sequences],dtype=np.int64).reshape(-1,7)

class AMFusion(nn.Module):
    def __init__(self,channels):
        super().__init__();self.channels=channels;self.width=32;self.heads=4
        self.embed=nn.Linear(channels,32);self.position=nn.Parameter(torch.randn(7,32)*.02)
        self.prompt=nn.Parameter(torch.randn(2,7,32)*.02)
        self.q=nn.ModuleList([nn.Linear(32,32) for _ in range(2)])
        self.k=nn.ModuleList([nn.Linear(32,32) for _ in range(2)])
        self.v=nn.ModuleList([nn.Linear(32,32) for _ in range(2)])
        self.merge=nn.Linear(64,32);self.norm=nn.LayerNorm(32)
        self.ff_in=nn.Linear(32,128);self.ff_out=nn.Linear(64,32)
        self.output=nn.Linear(32,channels);nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        self.mix_gate=nn.Sequential(nn.Linear(32,16),nn.GELU(),nn.Linear(16,2))
        nn.init.zeros_(self.mix_gate[-1].weight);nn.init.zeros_(self.mix_gate[-1].bias)
    def forward(self,x):
        batch=len(x);h=self.embed(x)+self.position
        split=lambda z:z.reshape(batch,7,4,8).transpose(1,2)
        parts=[]
        for branch in range(2):
            inp=h if branch==0 else F.relu(h).log1p()
            q=split(self.q[branch](self.prompt[branch][None].expand(batch,-1,-1)))
            k=split(self.k[branch](inp));v=split(self.v[branch](inp))
            weights=(q@k.transpose(-1,-2)/8**.5).softmax(-1)
            weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-8)
            val=weights@v
            if branch:
                lo=val.amin((1,2,3),keepdim=True);hi=val.amax((1,2,3),keepdim=True)
                val=((val-lo)/(hi-lo).clamp_min(1e-6)).exp()
            parts.append(val.transpose(1,2).reshape(batch,7,32))
        gates=2*self.mix_gate(torch.zeros_like(h.mean(1))).softmax(-1)
        h=h+self.merge(torch.cat([parts[j]*gates[:,j,None,None] for j in range(2)],-1))
        a,b=self.ff_in(self.norm(h)).chunk(2,-1);h=h+self.ff_out(a*F.gelu(b))
        return x+.1*self.output(h)

class Quadratic(nn.Module):
    def __init__(self):
        super().__init__();self.coefficient=nn.Parameter(torch.zeros(512))
    def forward(self,x):
        z=F.relu(x);return z+self.coefficient*z.square()

class ResidualBackbone(nn.Module):
    def __init__(self,base,quadratic):
        super().__init__();self.base=base
        if quadratic:
            for block in self.base.blocks[1:]:block[1]=Quadratic()
    def forward(self,x):
        x=self.base.blocks[0](x)
        for block in self.base.blocks[1:]:x=x+block(x)
        return x

class RegressionModel(nn.Module):
    def __init__(self,amfusion=True,backbone='quadratic'):
        super().__init__();assert backbone in ['original','residual','quadratic']
        self.use_amfusion=amfusion;self.backbone_kind=backbone
        self.core=TabM.make(n_num_features=0,cat_cardinalities=[20]*7,d_out=1,k=32,d_block=512,n_blocks=3,dropout=.1)
        if amfusion:
            with torch.random.fork_rng(devices=[]):
                # Replay only the RNG draws before AMFusion in historical initialization.
                # These temporary linear layers are immediately discarded, are not model
                # modules/parameters, and have no role in prediction or optimization.
                for n,h in [(23,24),(24,1),(24,24),(24,1)]:nn.Linear(n,h)
                self.interaction=AMFusion(20)
        if backbone!='original':self.core.backbone=ResidualBackbone(self.core.backbone,backbone=='quadratic')
    def forward(self,tokens):
        h=F.one_hot(tokens,20).float()
        if self.use_amfusion:h=self.interaction(h)
        return self.core.output(self.core.backbone(self.core.ensemble_view(h.flatten(1)))).squeeze(-1)
    def optimizer(self):
        groups=[dict(params=self.core.parameters(),lr=.002)]
        if self.use_amfusion:groups.append(dict(params=self.interaction.parameters(),lr=.001))
        return torch.optim.AdamW(groups,weight_decay=.0003)

def load_legacy(model,state):
    clean={}
    for k,v in state.items():
        if k.startswith(('ipf.','bcc.','pair.','spectral.')):continue
        if k.startswith('am.'):k='interaction.'+k[3:]
        if k.startswith('interaction.') and not model.use_amfusion:continue
        clean[k]=v
    model.load_state_dict(clean,strict=True)
