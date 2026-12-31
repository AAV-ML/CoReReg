"""Create an independent frozen package, without opening any test target arrays."""
from pathlib import Path
import ast,hashlib,json,shutil
W=Path(__file__).resolve().parent;P=W.parents[1]
B=P/'deliverables/AAV7_SpectralInteraction_FullPipeline_20261201'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,s):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert p.read_text(encoding='utf-8')==s,str(p)
    else:p.write_text(s,encoding='utf-8')
def copy(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():assert sha(src)==sha(dest)
    else:shutil.copy2(src,dest)
def node(source,name):
    tree=ast.parse(source);n=next(n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==name)
    return ast.get_source_segment(source,n)
source=(B/'src/initialization_compat.py').read_text(encoding='utf-8')
header='''"""Frozen seven-residue model. TabM and AMFormer-derived AMFusion retain attribution.
No physicochemical encoder or additional normalization is present in this model.
AMFusion's already-existing LayerNorm is retained unchanged.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tabm import TabM
ALPHABET='ACDEFGHIKLMNPQRSTVWY'
'''
body='''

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
'''
write(W/'src/model.py',header+'\n'+node(source,'encode')+'\n\n'+node(source,'AMFusion')+body)
write(W/'src/__init__.py','')
lstm_source=(P/'experiments/data_new_fit4function_lstm/lstm.py').read_text(encoding='utf-8')
write(W/'src/fit4function.py','''"""Fit4Function author architecture replica: legacy hard-sigmoid LSTM140/20.
Source: https://github.com/vector-engineering/fit4function/blob/main/utils_f4f.py
Original gate semantics were previously checked against the official HDF5 fixture.
Uses the original ARNDCQEGHILKMFPSTWYV alphabet, not canonical sorted indices.
"""
import torch
from torch import nn
from torch.nn import functional as F
ALPHABET='ARNDCQEGHILKMFPSTWYV'
'''+node(lstm_source,'Recurrent')+'\n\n'+node(lstm_source,'Model')+'\n')
for name in ['development.npz','development.csv','test.npz']:
    copy(B/'data'/name,W/'data/production'/name)
for task in ['huang_ly6a','huang_ly6c1']:
    for name in ['development.csv','test_inputs.csv','heldout_targets.csv','metadata.json']:
        copy(P/'external_validation/tasks'/task/name,W/'data'/task/name)
for name in ['reference_parity_fixture.npz','protocol.json']:
    copy(P/'experiments/data_new_fit4function_lstm'/name,W/'provenance/fit4function'/name)
copy(B/'src/common.py',W/'provenance/common_source.py')
print('Independent model and immutable dataset copies prepared; test targets not parsed')
