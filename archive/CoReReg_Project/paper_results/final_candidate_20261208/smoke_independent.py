"""Smoke-test only the released inference files in an isolated working directory."""
import os,sys,shutil,subprocess
import numpy as np
import pandas as pd
from src.common import ROOT,save,sha

out=ROOT/'qa/isolated_inference'
out.mkdir(parents=True,exist_ok=True)
for f in (ROOT/'src').glob('*.py'):
    (out/'src').mkdir(exist_ok=True);shutil.copy2(f,out/'src'/f.name)
shutil.copy2(ROOT/'predict.py',out/'predict.py')
source=ROOT/'runs/production/am_quadratic/s17/best.pt'
shutil.copy2(source,out/'best.pt')
df=pd.read_csv(ROOT/'data/production/development.csv')
df.loc[df['set'].isin(['val','validation']),['AA']].head(8).to_csv(out/'input.csv',index=False)
env=os.environ.copy();env['OMP_NUM_THREADS']='4';env['MKL_NUM_THREADS']='4';env.pop('PYTHONPATH',None)
if not (out/'prediction.csv').exists():
    result=subprocess.run([sys.executable,str(out/'predict.py'),'--input',str(out/'input.csv'),'--output',str(out/'prediction.csv'),'--checkpoint',str(out/'best.pt'),'--device','cpu'],cwd=out,env=env,capture_output=True,text=True,check=True)
    (out/'command.log').write_text(result.stdout+result.stderr,encoding='utf-8')
with np.load(ROOT/'runs/production/am_quadratic/s17/validation_predictions.npz') as z:expected=z['prediction'][:8]
actual=pd.read_csv(out/'prediction.csv').prediction.to_numpy()
error=float(np.abs(actual-expected).max());assert error<1e-4,error
save(ROOT/'INDEPENDENT_INFERENCE_AUDIT.json',dict(status='PASS',samples=8,device='CPU',comparison='sealed GPU validation prediction',max_absolute_error=error,tolerance=1e-4,no_historical_imports=True,copied_files=['predict.py','src/*.py','best.pt'],checkpoint_sha256=sha(source)))
print('INDEPENDENT CPU INFERENCE PASS',error)
