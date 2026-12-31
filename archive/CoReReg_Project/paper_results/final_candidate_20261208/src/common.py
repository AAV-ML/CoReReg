from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,random,time,importlib.metadata
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from scipy.stats import pearsonr,spearmanr
from .model import RegressionModel,encode,ALPHABET
from .baselines import MLP,CNN
from .fit4function import Model as F4F,ALPHABET as F4F_ALPHABET
ROOT=Path(__file__).resolve().parents[1]
SEEDS=[17,43,44,45,46]
TABM=['tabm','residual','quadratic','am_tabm','am_residual','am_quadratic']
TRADITIONAL=['ridge','random_forest','hist_gradient_boosting']
NEURAL=['mlp','cnn','fit4function_lstm']
METRICS=['RMSE','MAE','R2','Pearson','Spearman']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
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
def metrics(y,p):
    y=np.asarray(y,dtype=np.float64);p=np.asarray(p,dtype=np.float64)
    assert y.shape==p.shape and np.isfinite(y).all() and np.isfinite(p).all()
    return dict(RMSE=float(np.sqrt(mean_squared_error(y,p))),MAE=float(mean_absolute_error(y,p)),R2=float(r2_score(y,p)),Pearson=float(pearsonr(y,p).statistic),Spearman=float(spearmanr(y,p).statistic))
def selection_metrics(y,p):
    # Preserve historical float32 arithmetic for validation checkpoint selection.
    y=np.asarray(y,dtype=np.float32);p=np.asarray(p,dtype=np.float32)
    return dict(RMSE=float(np.sqrt(float(mean_squared_error(y,p)))) ,MAE=float(mean_absolute_error(y,p)),R2=float(r2_score(y,p)),Pearson=float(pearsonr(y,p).statistic),Spearman=float(spearmanr(y,p).statistic))
def make(name):
    if name in TABM:
        backbone=name.removeprefix('am_');return RegressionModel(name.startswith('am_'),'original' if backbone=='tabm' else backbone)
    return {'mlp':MLP,'cnn':CNN,'fit4function_lstm':F4F}[name]()
def development(task):
    f=pd.read_csv(ROOT/'data'/task/'development.csv');tr=np.flatnonzero(f['set']=='train');va=np.flatnonzero(f['set'].isin(['val','validation']))
    assert (len(tr),len(va))==(24000,5000) and len(f)==29000 and f.AA.is_unique
    assert f.AA.str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]{7}').all()
    if task=='production':
        with np.load(ROOT/'data/production/development.npz') as z:
            assert np.array_equal(encode(f.AA),z['x']) and np.array_equal(f.target.to_numpy(np.float32),z['target'])
            assert np.array_equal(tr,z['train']) and np.array_equal(va,z['validation'])
    return f,tr,va
def tokens(f,name,device='cuda'):
    x=encode(f.AA)
    if name=='fit4function_lstm':x=np.array([F4F_ALPHABET.index(a) for a in ALPHABET])[x]
    return torch.tensor(x,device=device)
@torch.inference_mode()
def predict(m,x,idx=None,batch=256):
    m.eval();idx=np.arange(len(x)) if idx is None else idx
    return np.concatenate([m(x[b]).reshape(len(b),-1).mean(1).cpu().numpy() for b in np.array_split(idx,max(1,int(np.ceil(len(idx)/batch))))])
def environment():return dict(gpu=torch.cuda.get_device_name(),cpu_threads=4,packages={p:importlib.metadata.version(p) for p in ['torch','tabm','numpy','pandas','scipy','scikit-learn','joblib','matplotlib']})
class Lock:
    def __enter__(self):
        self.path=ROOT/'.running.lock';fd=os.open(self.path,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,json.dumps(dict(pid=os.getpid(),time=now())).encode());os.close(fd)
    def __exit__(self,*a):self.path.unlink()
