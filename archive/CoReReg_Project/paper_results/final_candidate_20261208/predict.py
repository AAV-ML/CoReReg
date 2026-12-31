"""Independent final-model prediction; no imports from historical experiments."""
import argparse
from pathlib import Path
import pandas as pd
import torch
from src.model import RegressionModel,encode
from src.common import ROOT,predict
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path);p.add_argument('--seed',type=int,choices=[17,43,44,45,46],default=17);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
f=pd.read_csv(a.input);assert 'AA' in f
cp=a.checkpoint or ROOT/f'runs/production/am_quadratic/s{a.seed}/best.pt'
m=RegressionModel().to(a.device);payload=torch.load(cp,map_location='cpu',weights_only=False);m.load_state_dict(payload['state'],strict=True)
x=torch.tensor(encode(f.AA),device=a.device);f['prediction']=predict(m,x)
a.output.parent.mkdir(parents=True,exist_ok=True);f.to_csv(a.output,index=False,float_format='%.17g');print(a.output)
