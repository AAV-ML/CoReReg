from pathlib import Path
from datetime import datetime, timezone
import os,json,hashlib,time,random,importlib.metadata
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr,spearmanr
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from .model import RegressionModel,encode,ALPHABET
from .fit4function import Model as LSTM,ALPHABET as LSTM_ALPHABET

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent
TASKS=['Production','Production2','HepG2_bind','HepG2_tr','THLE_bind','THLE_tr','Liver']
MODELS=['fit4function_lstm','tabm','am_tabm','am_residual','am_quadratic']
SEEDS=[42]
METRICS=['RMSE','MAE','R2','Pearson','Spearman']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def now():return datetime.now(timezone.utc).isoformat()
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    if p.suffix=='.pt':torch.save(obj,tmp)
    else:tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    for i in range(60):
        try:os.replace(tmp,p);return
        except PermissionError:
            if i==59:raise
            time.sleep(.1)
def setup():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    assert torch.cuda.is_available()
def seed_all(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def make(name):
    if name=='fit4function_lstm':return LSTM()
    k=name.removeprefix('am_')
    return RegressionModel(name.startswith('am_'),'original' if k=='tabm' else k)
def tokens(f,name):
    a=encode(f.AA)
    if name=='fit4function_lstm':a=np.array([LSTM_ALPHABET.index(c) for c in ALPHABET])[a]
    return torch.tensor(a,device='cuda')
def development(task):
    f=pd.read_csv(ROOT/'data'/task/'development.csv')
    tr=np.flatnonzero(f['set']=='train');va=np.flatnonzero(f['set']=='validation')
    assert len(tr)+len(va)==len(f) and f.AA.is_unique and np.isfinite(f.target).all()
    encode(f.AA)
    return f,tr,va
@torch.inference_mode()
def predict(m,x,idx=None,batch=256,lstm=False):
    m.eval();idx=np.arange(len(x)) if idx is None else idx
    # LSTM keeps the historical contiguous split(500), TabM keeps array_split.
    batches=[idx[i:i+batch] for i in range(0,len(idx),batch)] if lstm else np.array_split(idx,max(1,int(np.ceil(len(idx)/batch))))
    return np.concatenate([m(x[ii]).reshape(len(ii),-1).mean(1).cpu().numpy() for ii in batches])
def metrics(y,p):
    y=np.asarray(y,dtype=np.float64);p=np.asarray(p,dtype=np.float64)
    assert y.shape==p.shape and np.isfinite(y).all() and np.isfinite(p).all()
    return dict(RMSE=float(np.sqrt(mean_squared_error(y,p))),MAE=float(mean_absolute_error(y,p)),R2=float(r2_score(y,p)),Pearson=float(pearsonr(y,p).statistic),Spearman=float(spearmanr(y,p).statistic))
def selection(y,p,lstm=False):
    if lstm:return metrics(y,p) # Historical functional LSTM selection uses original float64 CSV targets.
    y=np.asarray(y,dtype=np.float32);p=np.asarray(p,dtype=np.float32)
    return dict(RMSE=float(np.sqrt(float(mean_squared_error(y,p)))),MAE=float(mean_absolute_error(y,p)),R2=float(r2_score(y,p)),Pearson=float(pearsonr(y,p).statistic),Spearman=float(spearmanr(y,p).statistic))
def environment():return dict(python=__import__('sys').version,gpu=torch.cuda.get_device_name(),threads=4,packages={p:importlib.metadata.version(p) for p in ['torch','tabm','numpy','pandas','scipy','scikit-learn']})
def check_frozen(cfg):
    assert sha(ROOT/'protocol.json')==read(ROOT/'registered_at.json')['protocol_sha256']
    for name,h in cfg['code'].items():assert sha(ROOT/name)==h,('Code changed',name)
    for name,h in cfg['data'].items():assert sha(ROOT/name)==h,('Data changed',name)
def jobdir(job):return ROOT/'runs'/job['task']/job['model']/f"s{job['seed']}"
