"""Inference only. Accept trusted project checkpoints; no training or candidate selection."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from coreg.model import RegressionModel, encode, load_legacy

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--batch-size',type=int,default=256)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if a.batch_size<1:raise ValueError('batch-size must be positive')
    f=pd.read_csv(a.input)
    if 'AA' not in f or f.empty:raise ValueError('Nonempty CSV with AA column required')
    x=torch.tensor(encode(f.AA),device=a.device)
    m=RegressionModel().to(a.device)
    payload=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    load_legacy(m,payload['state'] if 'state' in payload else payload)
    m.eval()
    with torch.inference_mode():
        indices=np.array_split(np.arange(len(x)),max(1,int(np.ceil(len(x)/a.batch_size))))
        f['prediction']=np.concatenate([m(x[i]).mean(1).cpu().numpy() for i in indices])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    f.to_csv(a.output,index=False,float_format='%.17g')

if __name__=='__main__':main()
